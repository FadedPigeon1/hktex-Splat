"""Compare original Mitsuba ray training and lit HKS against shared ray targets."""

import argparse
from contextlib import ExitStack, nullcontext
from datetime import datetime, timezone
from functools import wraps
from itertools import repeat
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch

from hktex_splatting.utils.experiment_io import ROOT


def scale_epoch_schedulers(optimizers, epochs, updates):
    """Preserve the fraction of the original training run between LR changes."""
    if epochs < 1:
        raise ValueError('The original schedule must specify a positive epoch count')
    keys = {'StepLR': 'step_size', 'CosineAnnealingLR': 'T_max'}
    schedule = []
    for optimizer in optimizers:
        scheduler = optimizer.get('scheduler')
        if not scheduler:
            continue
        name = scheduler['name']
        if name not in keys:
            raise ValueError(f'No epoch-to-update scaling rule for {name}')
        key = keys[name]
        before = scheduler['args'][key]
        after = max(1, round(before * updates / epochs))
        scheduler['args'][key] = after
        schedule.append(dict(optimizer=optimizer['name'], scheduler=name, parameter=key,
                             original_epochs=before, benchmark_updates=after))
    return schedule


def batch_window(pool_size, batch_size, visit):
    """Return the start and size of a cyclic window in a fixed shuffled pool."""
    count = min(pool_size, batch_size)
    return (visit * count) % pool_size, count


def write_report(path, args, setup_seconds, results, *, frames=(), profiles=None):
    if args.timing_only:
        lines = ['# Original Mitsuba HKTex versus lit HKS update timing', '',
                 'Timing only. Camera projection agreement is reported in metrics.json. '
                 'This run does not establish comparable image quality.', '',
                 f'Common setup and target generation: {setup_seconds:.3f} s.', '',
                 f'Training ray budget per update: {args.batch_rays}.', '',
                 '| Method | Updates | Synchronized training (s) | ms/update |',
                 '|---|---:|---:|---:|']
        for label, rows in results.items():
            final = rows[-1]
            elapsed = final['training_seconds']
            count = final['update']
            lines.append(f'| {label} | {count} | {elapsed:.3f} | {1000 * elapsed / count:.3f} |')
        if args.independent_density:
            lines.extend(['', 'Native uses original density control. HKS uses its residual/cost policy.',
                          '', '| Method | Final kernels | Count-changing updates |',
                          '|---|---:|---|'])
            for label, rows in results.items():
                final = rows[-1]
                events = ', '.join(f"{e['update']} ({e['before']} → {e['after']})"
                                   for e in final['density_events'] if e['before'] != e['after'])
                lines.append(f"| {label} | {final['kernels']} | {events or 'None'} |")
        path.write_text('\n'.join(lines) + '\n')
        return
    lines = [
        '# Original Mitsuba HKTex versus lit HKS training', '',
        'Shared fixed-camera, object-foreground Mitsuba targets without a ground plane. '
        'Quality scores use only foreground pixels with verified projection, face and hit position agreement. '
        'Native retains its '
        'ray integrator and optimizer loop. HKS freshly rasterizes and uses analytic GGX. '
        'Training times include synchronization and first-update compilation. '
        'Target generation and held-out evaluations are timed separately.', '',
        'Both arms cycle through the same shuffled foreground pixels and scale the author’s '
        'epoch-based learning-rate schedule to the requested number of optimizer updates.', '',
        f'Common setup and target generation: {setup_seconds:.3f} s.',
        f'Held-out target: {args.target_psnr:g} dB (linear RGB clipped to [0, 1]).', '',
        '| Method | Updates | Training (s) | Evaluation (s) | Final PSNR (dB) | First observed target (s) | Final kernels |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for label, rows in results.items():
        final = rows[-1]
        first = next((row for row in rows if row['psnr_db'] >= args.target_psnr), None)
        reached = f"{first['training_seconds']:.3f}" if first is not None else 'Unreached'
        lines.append(f"| {label} | {final['update']} | {final['training_seconds']:.3f} | "
                     f"{final['evaluation_seconds']:.3f} | {final['psnr_db']:.3f} | {reached} | {final['kernels']} |")
    lines.extend(['', 'Target crossings are observed at evaluation checkpoints. '
                  'See metrics.json for the trajectory and kernel counts.', ''])
    lines.extend(['### Density changes', '', '| Method | Update | Kernels before | Kernels after |',
                  '|---|---:|---:|---:|'])
    for label, rows in results.items():
        for event in rows[-1]['density_events']:
            lines.append(f"| {label} | {event['update']} | {event['before']} | {event['after']} |")
    lines.extend(['### Held-out views', '', '| Method | View | PSNR (dB) | Pixels | Forward (s) |',
                  '|---|---|---:|---:|---:|'])
    for label, rows in results.items():
        for view, row in rows[-1]['views'].items():
            lines.append(f"| {label} | {view} | {row['psnr_db']:.3f} | "
                         f"{row['pixels']} | {row['forward_seconds']:.4f} |")
    lines.extend(['', '### Foreground coverage', '',
                  '| View | Raster pixels | Shared hits | Aligned pixels | Distinct sampled pixels |',
                  '|---|---:|---:|---:|---:|'])
    for f in frames:
        lines.append(f"| {f['view']} | {f['pixels'] + f['raster_only']} | {f['pixels']} | "
                     f"{f['aligned_pixels']} | {f['sampled_pixels']} |")
    lines.extend(['', '### Peak PyTorch memory for training and evaluation', '',
                  '| Method | Allocated (GiB) | Reserved (GiB) |', '|---|---:|---:|'])
    for label, rows in results.items():
        mem = rows[-1]['torch_peak_memory']
        lines.append(f"| {label} | {mem['allocated_bytes']/1024**3:.3f} | {mem['reserved_bytes']/1024**3:.3f} |")
    lines.extend(['', 'Mitsuba, Dr.Jit and OptiX allocations are outside the PyTorch memory counters.', ''])
    if profiles:
        lines.append('This is a diagnostic profile. Synchronized stage timings overlap and add overhead. '
                     'Use the unprofiled run for speed claims.')
        for label, profile in profiles.items():
            lines.extend(['', f'### {label} stages', '',
                          '| Stage | Calls | Inclusive ms/call |', '|---|---:|---:|'])
            for name, values in profile['stages'].items():
                lines.append(f"| `{name}` | {values['calls']} | "
                             f"{1000*values['wall_seconds']/values['calls']:.3f} |")
    path.write_text('\n'.join(lines))


def execute(args):
    print(f'RAY_TRAINING_START={args.output.resolve()}', flush=True)
    os.environ.setdefault('MPLBACKEND', 'Agg')
    import torch
    import mitsuba as mi
    import drjit as dr
    import numpy as np
    from omegaconf import OmegaConf

    if not torch.cuda.is_available():
        raise RuntimeError('This benchmark requires a CUDA GPU')
    mi.set_variant('cuda_ad_rgb')
    print(f'GPU: {torch.cuda.get_device_name()}', flush=True)

    import hktex
    from hktex import rendering
    from hktex.trainers.mitsuba_ray_trainer import UvTextureMitsubaRayTrainer
    from hktex.utils import load_config, seed_everything
    from hktex_splatting.rendering.cameras import cameras
    from hktex_splatting.rendering.cuda_mesh_raster import HksCudaMeshRaster
    from hktex_splatting.training.surface_adapter import surface_forward
    from hktex_splatting.training.surface_profile import SurfaceStageProfiler
    from hktex_splatting.training.training_checks import tree_hash
    from splatting_script.benchmarks.compare_rendering import check_camera

    def sync():
        dr.sync_thread()
        torch.cuda.synchronize()

    profiles = {}

    def stage(trainer, name):
        profiler = getattr(trainer, 'stage_profile', None)
        return profiler.stage(name) if profiler is not None else nullcontext()

    def instrument(stack, trainer, obj, name, label):
        original = getattr(obj, name)

        @wraps(original)
        def measured(*pos, **kw):
            with stage(trainer, label):
                result = original(*pos, **kw)
                if trainer.stage_profile.active():
                    dr.sync_thread()
                return result

        stack.enter_context(patch.object(obj, name, measured))

    class RecordedRayTrainer(UvTextureMitsubaRayTrainer):
        """Use the inherited optimisation loop with frozen rays and target RGB."""

        def prepare_batch(self, data, scene, seed):
            if self.update == 0:
                self.evaluate(self, 0)
            elif self.update % args.eval_every == 0:
                self.evaluate(self, self.update)
            self.profile_state.step_index = self.update
            self.frame, self.sample_indices = training_sample(self.update)
            self.update += 1
            return dict(self.frame['ray_batch'], batches=self.sample_indices[None])

        def _render_gt_rays(self, ray, pos, s_idx, seed):
            return mi.Color3f(self.frame['target'][self.sample_indices].T.contiguous())

        def _post_optimizer_step(self):
            super()._post_optimizer_step()
            count = self.model.model.N_sources
            if count != self.previous_kernel_count:
                self.density_events.append(dict(update=self.update, before=self.previous_kernel_count, after=count))
                self.previous_kernel_count = count

        @staticmethod
        def plot_errors(errors_lists):
            # Evaluation checkpoints below capture the trajectory without live plotting.
            return None

    sync()
    setup_start = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_float32_matmul_precision('high')
    cfg = load_config(args.config, args.renderer_config, cli_args=[
        f'data.mesh_path={args.mesh.resolve()}',
        f'exp_root_dir={args.output / "config"}', 'use_timestamp=false',
        f'seed={args.seed}', f'trainer.network.model.n_sources={args.kernels}',
        'trainer.network.eigen_albo.use_precomputed=true',
        'trainer.network.eigen_albo.error_if_not_precomputed=true',
        'trainer.data_initialisation_random_ratio=1.0',
        'trainer.loss_type=l1_loss', 'trainer.use_linear_gamma_space=false',
        'trainer.use_hdr=false', 'renderer.ground_plane_config.activated=false',
        *(['trainer.network.tracer.avoid_holes=false'] if args.boundary_stop else []),
    ], n_gpus=1)
    if cfg.trainer_type != 'trainers.uv-texture-mitsuba-ray' or not cfg.trainer.use_knn_implementation:
        raise ValueError('Expected the original KNN Mitsuba ray trainer configuration')
    schedule = scale_epoch_schedulers(cfg.trainer.optimizers, cfg.optim.iters, args.iterations)
    print(f'Learning-rate schedule: {schedule}', flush=True)
    seed_everything(args.seed)
    data = hktex.find(cfg.data_type)(cfg.data)
    data.prepare_data()
    data.setup('fit')
    print('Mesh loaded. Initializing CUDA rasterizer.', flush=True)
    try:
        raster = HksCudaMeshRaster(data.mesh.vertices, data.mesh.faces, near=args.near)
    except RuntimeError as exc:
        if 'Cuda error: 209' not in str(exc):
            raise
        major, minor = torch.cuda.get_device_capability()
        raise RuntimeError(
            f'nvdiffrast lacks a CUDA kernel for {torch.cuda.get_device_name()} '
            f'(compute capability {major}.{minor}). Use a compatible GPU allocation '
            'or rebuild nvdiffrast for this compute capability.'
        ) from exc
    print('Rasterizer ready. Loading original HKTex model and spectral data.', flush=True)
    native = RecordedRayTrainer(cfg.trainer, data, renderer_cfg=cfg.renderer)
    model_state = {key: value.detach().cpu().clone() for key, value in native.model.state_dict().items()}
    definitions = cameras(path=args.cameras, resolution=args.resolution)
    camera_config = OmegaConf.to_container(cfg.renderer.camera_config, resolve=True)
    camera_config.update(img_width=args.resolution, img_height=args.resolution, near_clip=args.near)
    if camera_config['camera_type'] != 'perspective':
        raise ValueError('Matched center rays require a perspective sensor')
    triangles = raster.vertices[raster.faces.long()]
    normals = torch.nn.functional.normalize(torch.linalg.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), dim=1)
    del triangles
    mesh_no_texture = native.renderer.mesh_notex_to_mitsuba(data.mesh)
    visibility_scene = native.renderer.make_scene(mesh_no_texture, with_params=False)

    @torch.no_grad()
    def prepare_frame(name, index, *, training):
        camera = definitions[name]
        sensor_config = native.renderer.set_centre_looking_camera(camera_config,
            to_world=mi.ScalarTransform4f().look_at(
                origin=camera['position'], target=camera['target'], up=camera['up']))
        sensor_config.update(fov=camera['fov_y_degrees'], fov_axis='y')
        sensor = mi.load_dict(sensor_config)
        check_camera(sensor, camera, mi, np)
        ids, bary, _ = raster.buffers(camera, include_depth=False)
        pixels = torch.where(ids.flatten() >= 0)[0]
        if not len(pixels):
            raise ValueError(f'{name} has no rasterized object pixels')
        screen = torch.stack((pixels % args.resolution, pixels // args.resolution), dim=1)
        screen = (screen.float() + .5) / args.resolution
        ray, _ = sensor.sample_ray(0., .5, mi.Point2f(screen.T.contiguous()), mi.Point2f(.5, .5))
        hit = visibility_scene.ray_intersect(ray)
        faces = ids.flatten()[pixels].long()
        corners = raster.vertices[raster.faces.long()[faces]]
        positions = (corners * bary.reshape(-1, 3)[pixels, :, None]).sum(1)
        ray_positions = hit.p.torch().T
        tolerance = 2e-5 * raster.vertices.abs().amax().clamp_min(1)
        origins, directions = ray.o.torch().T, ray.d.torch().T
        offsets = positions - origins
        direction_length_sq = directions.square().sum(dim=1, keepdim=True)
        ray_depth = (offsets * directions).sum(dim=1, keepdim=True) / direction_length_sq
        ray_error = (offsets - ray_depth * directions).abs().amax(1)
        on_ray = (ray_error <= tolerance) & (ray_depth[:, 0] > 0)
        if not on_ray.all():
            message = (
                f'{name} raster points do not project to Mitsuba pixel-center rays: '
                f'peak error {ray_error.max().item():.3g}, tolerance {tolerance.item():.3g}'
            )
            print(f'Camera alignment: {message}', flush=True)

        # The two pipelines can resolve coverage or occlusion differently on
        # the same ray. Match supervision by pixel, and retain both hit IDs
        # for each method's density statistics.
        valid_hit = hit.is_valid().torch()
        hit_faces = hit.prim_index.torch().long()
        same_face = valid_hit & (hit_faces == faces)
        position_error = (ray_positions - positions).abs().amax(1)
        aligned = on_ray & same_face & (position_error <= tolerance)
        kept = torch.where(valid_hit if args.timing_only else aligned)[0]
        if not len(kept):
            raise RuntimeError(f'{name} has no usable foreground pixels')
        shared = int(valid_hit.sum())
        alignment = dict(pixels=shared, raster_only=len(valid_hit) - shared,
            aligned_pixels=int(aligned.sum()), excluded_from_quality=shared - int(aligned.sum()),
            matching_faces=int(same_face.sum()),
            matching_positions=int((valid_hit & (position_error <= tolerance)).sum()),
            max_hit_position_difference=position_error[kept].max().item(),
            max_projection_error=ray_error.max().item())
        pixels = pixels[kept]
        kept_faces = faces[kept]
        count = len(pixels)
        ray_batch = dict(ray_data=(origins[kept].contiguous(), directions[kept].contiguous(), ray.wavelengths),
                         ray_pos=screen[kept], ray_sensor_idx=torch.zeros_like(pixels),
                         ray_hit_face_ids=hit_faces[kept], ray_hit_points=ray_positions[kept],
                         batches=torch.arange(count, device=pixels.device)[None], seed_offset=0)
        target_rgb = trace_frame(native, native.gt_scene, ray_batch, args.seed + 10000 + index)
        if target_rgb.shape != (count, 3) or not torch.isfinite(target_rgb).all():
            raise RuntimeError(f'Invalid ray-traced targets for {name}')
        alignment['sampled_pixels'] = 0 if training else count
        print(f"{name}: {count}/{alignment['pixels']} shared pixels in the {'training pool' if training else 'evaluation mask'}, "
              f"{alignment['matching_faces']} matching triangle IDs before sampling", flush=True)
        return dict(name=name, camera=camera, ids=ids.clone(), pixels=pixels, ray_batch=ray_batch,
                    target=target_rgb, alignment=alignment,
                    raster_hit_faces=kept_faces, raster_hit_points=positions[kept],
                    light_normal=normals[kept_faces])

    def make_rays(trainer, batch, spp, indices):
        o, d, wavelengths = batch['ray_data']
        return trainer._make_rays(o, d, indices, spp, wavelengths,
                                  batch['ray_pos'], batch['ray_sensor_idx'])

    def trace(trainer, scene, ray, spp, seed):
        return rendering.integrate_ray_samples(
            rendering.render_ray(scene, integrator=trainer.integrator, ray=ray, spp=spp, seed=seed), spp)

    def trace_frame(trainer, scene, batch, seed):
        indices = batch['batches'][0]
        chunks = indices.split(args.eval_batch_rays)
        parts = []
        with dr.suspend_grad():
            for i, chunk in enumerate(chunks):
                ray, _, _ = make_rays(trainer, batch, args.target_spp, chunk)
                result = dr.clip(trace(trainer, scene, ray, args.target_spp, seed + i * 100), 0., 1.)
                parts.append(result.torch().T.contiguous())
        return torch.cat(parts) if len(parts) > 1 else parts[0]

    print('Preparing shared Mitsuba targets.', flush=True)
    train_frames = [prepare_frame(name, i, training=True)
                    for i, name in enumerate(('top', 'side', 'three_quarter', 'logo_closeup'))]
    sampler = np.random.default_rng(args.seed)
    for i, frame in enumerate(train_frames):
        pool = len(frame['pixels'])
        frame['pixel_order'] = torch.tensor(sampler.permutation(pool), device=frame['pixels'].device)
        visits = len(range(i, args.iterations, len(train_frames)))
        frame['alignment']['sampled_pixels'] = min(pool, visits * args.batch_rays)
        frame['alignment']['pool_pixels'] = pool

    def training_sample(step):
        visit, view = divmod(step, len(train_frames))
        frame = train_frames[view]
        order = frame['pixel_order']
        begin, count = batch_window(len(order), args.batch_rays, visit)
        offsets = torch.arange(count, device=order.device)
        # DeviceCameraSurface and both targets must use identical row-major order.
        indices = order[(begin + offsets) % len(order)].sort().values
        return frame, indices
    heldout = []
    evaluation_scene = None
    if not args.timing_only:
        heldout = [prepare_frame(name, i + len(train_frames), training=False)
                   for i, name in enumerate(('heldout_left', 'heldout_right'))]
        evaluation_mesh, _ = native.renderer.mesh_to_mitsuba(data.mesh, native.model)
        evaluation_scene = native.renderer.make_scene(evaluation_mesh, with_params=False)
        del evaluation_mesh

    @torch.no_grad()
    def predict_native(trainer, frame, index):
        rgb = trace_frame(trainer, evaluation_scene, frame['ray_batch'], args.seed + 20000 + index)
        trainer.reset_knn()
        return rgb.clamp(0., 1.)

    def predict_hks(trainer, frame, index, *, density=False):
        with stage(trainer, 'camera_raster'):
            ids, bary, _ = raster.buffers(frame['camera'], include_depth=False)
        torch._assert_async((ids == frame['ids']).all(), 'Camera visibility changed during HKS training')
        pixels = frame['pixels']
        selected = torch.full(ids.shape, -1, dtype=ids.dtype, device=ids.device)
        fids = ids.flatten()[pixels]
        selected.view(-1)[pixels] = fids
        bc = bary.reshape(-1, 3)[pixels]
        positions = (raster.vertices[raster.faces.long()[fids.long()]] * bc[:, :, None]).sum(1)
        batch = dict(face_id=fids, bary=bc, _camera_device=True, _camera_ids=selected,
                     _camera_bary=bary, _camera_pixels=pixels, lighting_normal=frame['light_normal'],
                     lighting_view=positions.new_tensor(frame['camera']['position']) - positions)
        if density:
            rgb, tape = surface_forward(trainer.hks, batch, trace=True)
            return rgb.clamp(0., 1.), tape, batch
        return surface_forward(trainer.hks, batch).clamp(0., 1.)

    def run_arm(label, trainer, predict, train):
        rows = []
        evaluation_seconds = 0.
        trainer.profile_state = SimpleNamespace(_initial_recorded=True, step_index=-1, device=trainer.device)
        trainer.stage_profile = (SurfaceStageProfiler(torch, trainer.profile_state,
                                 args.profile_start, args.profile_steps) if args.profile_steps else None)
        if hasattr(trainer, 'hks'):
            trainer.hks.surface_profiler = trainer.stage_profile
        sync()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()

        @torch.no_grad()
        def evaluate(trainer, update):
            nonlocal evaluation_seconds
            if args.timing_only:
                return
            sync()
            before = time.perf_counter()
            trainer.profile_state.step_index = -1
            squared, elements = 0., 0
            views = {}
            for i, frame in enumerate(heldout):
                sync()
                forward_start = time.perf_counter()
                rgb = predict(trainer, frame, i)
                sync()
                forward_seconds = time.perf_counter() - forward_start
                error = (rgb - frame['target']).square().sum().item()
                squared += error
                elements += rgb.numel()
                views[frame['name']] = dict(psnr_db=-10 * math.log10(max(error / rgb.numel(), 1e-16)),
                    pixels=len(rgb), forward_seconds=forward_seconds)
                if update == args.iterations:
                    save_image(label, frame, rgb)
            if not math.isfinite(squared):
                raise RuntimeError(f'Nonfinite held-out error for {label}')
            sync()
            elapsed = before - start - evaluation_seconds
            evaluation_seconds += time.perf_counter() - before
            row = dict(update=update, training_seconds=elapsed, evaluation_seconds=evaluation_seconds,
                       psnr_db=-10 * math.log10(max(squared / elements, 1e-16)),
                       kernels=int(trainer.model.model.N_sources),
                       density_events=list(trainer.density_events), views=views,
                       learning_rates=[[group['lr'] for group in opt.param_groups] for opt in trainer.optimizers])
            rows.append(row)
            print(f"{label} update {update}: {row['psnr_db']:.2f} dB, {elapsed:.2f} s training", flush=True)

        with ExitStack() as stack:
            if trainer.stage_profile is not None:
                if not hasattr(trainer, 'hks'):
                    instrument(stack, trainer, rendering, 'render_ray', 'mitsuba_forward')
                    instrument(stack, trainer, dr, 'backward', 'mitsuba_backward')
                    instrument(stack, trainer, trainer, '_ray_topk_from_first_hits', 'native_density_contributions')
                for i, optimizer in enumerate(trainer.optimizers):
                    instrument(stack, trainer, optimizer, 'step', f'optimizer/{i}')
                for controller in trainer.density_controllers:
                    for method in ('pre_backward_step', 'post_backward_step'):
                        instrument(stack, trainer, controller, method, f'density/{type(controller).__name__}/{method}')
                if hasattr(trainer, 'custom_density'):
                    for method in ('observe', 'pre_backward_step', 'post_backward_step'):
                        instrument(stack, trainer, trainer.custom_density, method, f'hks_density/{method}')
            train(evaluate)
        if trainer.stage_profile is not None:
            profiles[label] = trainer.stage_profile.summary()
        if args.timing_only:
            sync()
            elapsed = time.perf_counter() - start
            print(f'{label}: {args.iterations} updates in {elapsed:.3f} s', flush=True)
            return [dict(update=args.iterations, training_seconds=elapsed,
                         kernels=int(trainer.model.model.N_sources),
                         density_events=list(trainer.density_events))]
        evaluate(trainer, args.iterations)
        rows[-1]['torch_peak_memory'] = dict(allocated_bytes=torch.cuda.max_memory_allocated(),
                                             reserved_bytes=torch.cuda.max_memory_reserved())
        return rows

    def save_image(label, frame, rgb):
        from PIL import Image
        image = rgb.new_zeros((args.resolution**2, 3))
        image[frame['pixels']] = rgb
        srgb = torch.where(image <= .0031308, 12.92*image, 1.055*image.pow(1/2.4)-.055)
        pixels = (255*srgb.clamp(0, 1)).round().byte().reshape(args.resolution, args.resolution, 3)
        Image.fromarray(pixels.cpu().numpy()).save(args.output / f'{label}_{frame["name"]}.png')

    def hks_train(trainer, evaluate):
        evaluate(trainer, 0)
        for step in range(args.iterations):
            trainer.update = step + 1
            trainer.profile_state.step_index = step
            pool, indices = training_sample(step)
            frame = dict(pool)
            for key in ('pixels', 'target', 'light_normal', 'raster_hit_faces', 'raster_hit_points'):
                frame[key] = pool[key][indices]
            for optimizer in trainer.optimizers:
                trainer.foreach_callback(lambda cb: cb.on_before_zero_grad(trainer, optimizer))
                optimizer.zero_grad()
            custom = getattr(trainer, 'custom_density', None)
            if custom is not None and step < custom.cfg.stop_iter:
                rgb, tape, batch = predict_hks(trainer, frame, 0, density=True)
                kernels = tape['support_kernels'].long()
                counts = rgb.new_zeros(trainer.model.model.N_sources)
                counts.scatter_add_(0, kernels, torch.ones_like(kernels, dtype=counts.dtype))
                custom.observe(batch, counts)
                width = trainer.model.model.cfg.knn_inner_k or 30
                custom.pre_backward_step(step, rgb.detach(), frame['target'],
                    tape['top'][:, :width].T[..., None].detach(),
                    tape['weights'][:, :width].T[..., None].detach())
            else:
                rgb = predict_hks(trainer, frame, 0)
            loss = (rgb - frame['target']).abs().sum(dim=1).mean()
            torch._assert_async(torch.isfinite(loss), 'Nonfinite HKS training loss')
            # Use the original first-hit statistics and density controllers in both arms.
            if custom is None and trainer.has_density_controllers:
                stats = trainer._ray_topk_from_first_hits(frame['raster_hit_points'], frame['raster_hit_faces'])
                contributions, top, weights, kernel_info = stats
                for controller in trainer.density_controllers:
                    controller.pre_backward_step(step=step, rendered_colours=rgb.detach(),
                        gt_colours=frame['target'], kernel_contributions=contributions,
                        topk_kernel_idxs=top, topk_kernel_contribs=weights)
            trainer.foreach_callback(lambda cb: cb.on_before_backward(trainer, loss))
            with stage(trainer, 'hks_backward'):
                loss.backward()
            if step == 0:
                for param in trainer.model.parameters():
                    if param.grad is not None:
                        torch._assert_async(torch.isfinite(param.grad).all(), 'Nonfinite HKS gradient')
            trainer.foreach_callback(lambda cb: cb.on_after_backward(trainer))
            if custom is not None:
                event_count = len(custom.events)
                custom.post_backward_step(step)
                if len(custom.events) != event_count:
                    event = dict(custom.events[-1], update=step + 1)
                    trainer.density_events.append(event)
                    trainer.previous_kernel_count = event['after']
                    print(f'HKS density update {step + 1}: {event}', flush=True)
            else:
                for controller in trainer.density_controllers:
                    controller.refresh_state()
                    controller.post_backward_step(step=step, eigalbo_interp=trainer.model.eigalbo_interp,
                        kernel_info=kernel_info, tracer=trainer.model.tracer)
            for optimizer in trainer.optimizers:
                trainer.foreach_callback(lambda cb: cb.on_before_optimizer_step(trainer, optimizer))
                try:
                    optimizer.step()
                except RuntimeError as exc:
                    raise RuntimeError(f'HKS optimizer failed on update {step + 1}') from exc
            trainer._post_optimizer_step()
            trainer.reset_knn()
            for scheduler in trainer.schedulers:
                scheduler.step()
            if step == 0 or (step + 1) % 100 == 0:
                print(f'HKS finished update {step + 1}; kernels={trainer.model.model.N_sources}', flush=True)
            if (step + 1) % args.eval_every == 0 and step + 1 != args.iterations:
                evaluate(trainer, step + 1)

    data.train_dataloader = lambda: repeat(None)
    for frame in heldout:
        save_image('Mitsuba target', frame, frame['target'])
    initialization = tree_hash(model_state)
    supervision = tree_hash([(frame['pixels'], frame['target'], frame.get('pixel_order'))
                             for frame in train_frames + heldout])
    (args.output / 'resolved_config.yaml').write_text(OmegaConf.to_yaml(cfg, resolve=True))
    sync()
    setup_seconds = time.perf_counter() - setup_start

    def native_train(evaluate):
        native.update, native.evaluate = 0, evaluate
        native.optimise(n_iter=args.iterations)
        if native.update != args.iterations:
            raise RuntimeError('Native trainer did not run the expected update count')

    native.density_events, native.previous_kernel_count = [], native.model.model.N_sources
    results = {'Original Mitsuba HKTex': run_arm('Native', native, predict_native, native_train)}
    del evaluation_scene, visibility_scene, mesh_no_texture, native
    torch.cuda.empty_cache()
    dr.flush_malloc_cache()

    seed_everything(args.seed)
    hks_setup_start = time.perf_counter()
    hks = RecordedRayTrainer(cfg.trainer, data, renderer_cfg=cfg.renderer)
    hks.model.load_state_dict(model_state, strict=True)
    if tree_hash(hks.model.state_dict()) != initialization:
        raise RuntimeError('Initial HKS state differs from native')
    hks.hks = SimpleNamespace(model=hks.model.model, mesh=hks.mesh, eigalbo_interp=hks.model.eigalbo_interp,
        surface_options=dict(surface_adapter='direct', support_domain='spectral', support_cap=0,
                             corner_evaluation='parallel', max_buffer_mib=2048, max_contributions=67108864,
                             lighting=dict(mode='ggx', roughness=.112565)))
    hks.density_events, hks.previous_kernel_count = [], hks.model.model.N_sources
    if args.independent_density:
        from hktex_splatting.training.density_controllers import HksDensity
        hks.custom_density = HksDensity(SimpleNamespace(
            model=hks.model.model, mesh=hks.mesh, optimizers=hks.optimizers))
    sync()
    hks_setup_seconds = time.perf_counter() - hks_setup_start
    results['Lit HKS'] = run_arm('HKS', hks, predict_hks, lambda evaluate: hks_train(hks, evaluate))
    metrics = dict(gpu=torch.cuda.get_device_name(), protocol=vars(args), setup_seconds=setup_seconds,
                   hks_setup_seconds=hks_setup_seconds, native_training_spp=cfg.trainer.grad_spp,
                   learning_rate_schedule=schedule,
                   initial_state_sha256=initialization, shared_targets_sha256=supervision,
                   frames=[dict(view=f['name'], **f['alignment'])
                           for f in train_frames + heldout], methods=results, profiles=profiles)
    (args.output / 'metrics.json').write_text(json.dumps(metrics, indent=2, default=str) + '\n')
    report = args.output / 'comparison.md'
    write_report(report, args, setup_seconds, results, frames=metrics['frames'], profiles=profiles)
    print(f'RAY_TRAINING_REPORT={report.resolve()}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/multiview_hktex_knn_ray_small.yaml')
    parser.add_argument('--renderer-config', type=Path, default=ROOT / 'configs/render_ray.yaml')
    parser.add_argument('--mesh', type=Path, default=ROOT / 'data/converse/prepared/converse__free.glb')
    parser.add_argument('--cameras', type=Path, default=ROOT / 'data/converse/cameras.json')
    parser.add_argument('--resolution', type=int, default=64)
    parser.add_argument('--kernels', type=int, default=1000)
    parser.add_argument('--iterations', type=int, default=8)
    parser.add_argument('--batch-rays', type=int, default=128,
        help='Maximum shared foreground pixels per training update; held-out frames use all shared pixels.')
    parser.add_argument('--eval-every', type=int, default=4)
    parser.add_argument('--eval-batch-rays', type=int, default=256)
    parser.add_argument('--profile-start', type=int, default=0, help='Zero-based first profiled update.')
    parser.add_argument('--profile-steps', type=int, default=0, help='Diagnostic profiling window length.')
    parser.add_argument('--target-spp', type=int, default=32)
    parser.add_argument('--target-psnr', type=float, default=20.)
    parser.add_argument('--timing-only', action='store_true',
        help='Time training updates without held-out evaluation. Report projection mismatches as warnings.')
    parser.add_argument('--independent-density', action='store_true',
        help='Use original density control for Mitsuba and the HKS residual/cost policy for lit HKS.')
    parser.add_argument('--boundary-stop', action='store_true',
        help='Stop geodesic updates at mesh boundaries in both arms.')
    parser.add_argument('--near', type=float, default=.01)
    parser.add_argument('--seed', type=int, default=0)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    parser.add_argument('--output', type=Path, default=ROOT / 'experiments' / f'ray_training_{stamp}')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if min(args.resolution, args.kernels, args.iterations, args.batch_rays, args.eval_every,
           args.eval_batch_rays, args.target_spp) < 1:
        parser.error('Resolution, kernels, updates, batch rays, evaluation interval and target SPP must be positive')
    if args.profile_start < 0 or args.profile_steps < 0 or (
            args.profile_steps and args.profile_start + args.profile_steps > args.iterations):
        parser.error('The profile window must fit within the training updates')
    if args.profile_steps and args.timing_only:
        parser.error('Use a separate diagnostic profile without --timing-only')
    if not math.isfinite(args.target_psnr) or not 0 < args.near < math.inf:
        parser.error('PSNR must be finite and the near plane must be finite and positive')
    if args.independent_density and args.kernels >= 5000:
        parser.error('The HKS policy needs fewer than 5000 initial kernels to leave room for densification')
    for source in (args.config, args.renderer_config, args.mesh, args.cameras):
        if not source.is_file():
            parser.error(f'Missing input {source}')
    if args.execute:
        execute(args)
    else:
        print(json.dumps(dict(protocol='fixed_camera_ray_training', gpu_started=False, **vars(args)),
                         indent=2, default=str))


if __name__ == '__main__':
    main()
