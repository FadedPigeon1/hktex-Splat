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
from tempfile import TemporaryDirectory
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


def author_orbit_cameras(dataset, renderer, mi, torch, *, resolution, seed, train_views, heldout_views):
    """Draw disjoint camera pools with the upstream sampler and camera transform."""
    from hktex_splatting.utils.reference_assets import _camera_from_record

    if dataset.has_tiles():
        raise ValueError('Author orbit replay requires an upstream config without random crops')
    train_names = [f'orbit_train_{i:02d}' for i in range(train_views)]
    heldout_names = [f'orbit_heldout_{i:02d}' for i in range(heldout_views)]
    definitions = {}
    for names, pool_seed in ((train_names, seed), (heldout_names, seed + 1)):
        if not names:
            continue
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(pool_seed)
            batch = dataset.sample_N(len(names))
        for i, name in enumerate(names):
            fields = {key: values[i].item() for key, values in batch['cameras'].items()}
            sensor = renderer.get_camera_params(**fields, **batch['extra_overrides'])
            if sensor['type'] != 'perspective':
                raise ValueError('Author orbit replay requires a perspective camera')
            origin = sensor['to_world'] @ mi.ScalarPoint3f(0., 0., 0.)
            definitions[name] = _camera_from_record(
                dict(position=list(origin), target=[0., 0., 0.],
                     fov_y_degrees=float(sensor['fov']), upstream_sample=fields), name, resolution)
    return definitions, train_names, heldout_names


def integrate_principled_environment(mi, *, view_bins=128, elevation_bins=64, azimuth_bins=128):
    """Integrate the upstream default principled BRDF against a unit sky."""
    import numpy as np

    # Midpoint quadrature in solid angle. Mitsuba eval includes the output cosine.
    cos_view = np.linspace(0., 1., view_bins, dtype=np.float32).clip(1e-4, 1.)
    cos_light = (np.arange(elevation_bins, dtype=np.float32) + .5) / elevation_bins
    phi = (np.arange(azimuth_bins, dtype=np.float32) + .5) * (2 * np.pi / azimuth_bins)
    mu, z, phi = (value.ravel() for value in np.meshgrid(cos_view, cos_light, phi, indexing='ij'))
    si = mi.SurfaceInteraction3f()
    si.wi = mi.Vector3f(mi.Float(np.sqrt(1 - mu**2)), 0., mi.Float(mu))
    radius = np.sqrt(1 - z**2)
    light_dir = mi.Vector3f(mi.Float(radius*np.cos(phi)), mi.Float(radius*np.sin(phi)), mi.Float(z))
    context = mi.BSDFContext()

    def integrate(rgb):
        bsdf = mi.load_dict({'type': 'principled', 'base_color': {'type': 'rgb', 'value': rgb}})
        value = bsdf.eval(context, si, light_dir).numpy()
        return (2 * np.pi * value.reshape(3, view_bins, -1).mean(axis=2, dtype=np.float64)).T

    black = integrate([0., 0., 0.])
    white = integrate([1., 1., 1.])
    gain = white - black
    probe = [.2, .4, .7]
    if (not np.isfinite(white).all() or not np.isfinite(black).all() or
            np.any(gain < 0) or not np.allclose(black, black[:, :1], atol=2e-5, rtol=0.) or
            not np.allclose(gain, gain[:, :1], atol=2e-5, rtol=0.) or
            not np.allclose(integrate(probe), black + gain * probe, atol=2e-5, rtol=0.)):
        raise RuntimeError('Default Mitsuba material is incompatible with the constant-environment table')
    return np.column_stack((black[:, 0], gain[:, 0])).astype(np.float32)


def write_report(path, args, setup_seconds, results, *, frames=(), profiles=None, author_images=None):
    if args.timing_only:
        lines = ['# Original Mitsuba HKTex versus lit HKS update timing', '',
                 'Timing only. Camera projection agreement is reported in metrics.json. '
                 'This run does not establish comparable image quality.', '',
                 f'Common setup and target generation: {setup_seconds:.3f} s.', '',
                 f'Training ray budget per update: {args.batch_rays}. HKS lighting: {args.hks_lighting}.', '',
                 f'Camera protocol: {args.camera_protocol}. See camera_sequence.json for the sampled poses.', '',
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
        f'ray integrator and optimizer loop. HKS freshly rasterizes with {args.hks_lighting} lighting. '
        'Training times include synchronization and first-update compilation. '
        'Target generation and held-out evaluations are timed separately.', '',
        'Both arms cycle through the same shuffled foreground pixels and scale the author’s '
        'epoch-based learning-rate schedule to the requested number of optimizer updates.', '',
        f'Camera protocol: {args.camera_protocol}. See camera_sequence.json for the sampled poses.',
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
    if author_images:
        lines.extend(['### Final full-image metrics using the authors’ metric functions', '',
                      'Computed on the complete held-out 8-bit sRGB images, including background. '
                      'Mitsuba uses the original tiled renderer and OptiX denoiser. '
                      'These scores use a different pixel domain and color space from the training curve.', '',
                      '| Method | MSE | PSNR (dB) | SSIM | MS-SSIM | LPIPS ↓ | Final render (s) | PT (KiB) | NPZ (KiB) |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for label, row in author_images['methods'].items():
            values = row['metrics']
            lines.append(f"| {label} | {values['mse']:.6f} | {values['psnr']:.3f} | "
                         f"{values['ssim']:.4f} | {values['ms_ssim']:.4f} | {values['lpips']:.4f} | "
                         f"{sum(row['view_render_seconds'].values()):.3f} | "
                         f"{row['torch_kib']:.1f} | {row['numpy_kib']:.1f} |")
        lines.extend(['', 'Render time covers the held-out views after renderer and KNN setup. Setup, target rendering, '
                      'and image-metric time are reported separately in metrics.json.', ''])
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

    if args.author_image_metrics:
        # Preflight the pretrained LPIPS dependency before starting any optimization.
        from pathlib import PurePosixPath
        from torchvision.models import SqueezeNet1_1_Weights

        weights = SqueezeNet1_1_Weights.DEFAULT
        checkpoint = Path(torch.hub.get_dir()) / 'checkpoints' / PurePosixPath(weights.url).name
        if not checkpoint.is_file():
            raise FileNotFoundError(f'Cache the upstream LPIPS backbone before launching: {weights.url} → {checkpoint}')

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
        'trainer.loss_type=l1_loss',
        *(['trainer.use_linear_gamma_space=false'] if args.loss_space == 'linear' else []),
        'trainer.use_hdr=false', 'renderer.ground_plane_config.activated=false',
        *(['trainer.network.tracer.avoid_holes=false'] if args.boundary_stop else []),
    ], n_gpus=1)
    if cfg.trainer_type != 'trainers.uv-texture-mitsuba-ray' or not cfg.trainer.use_knn_implementation:
        raise ValueError('Expected the original KNN Mitsuba ray trainer configuration')
    if args.author_image_metrics and (cfg.renderer.emitter_config.envmap_path is not None or
            cfg.renderer.integrator_config.hide_emitters):
        raise ValueError('Full-image evaluation requires a visible constant Mitsuba environment')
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
    if args.camera_protocol == 'author-orbit':
        definitions, train_names, heldout_names = author_orbit_cameras(
            data.train_dataset, native.renderer, mi, torch, resolution=args.resolution, seed=args.seed,
            train_views=args.orbit_train_views or cfg.data.batch_size,
            heldout_views=0 if args.timing_only else args.orbit_heldout_views or cfg.renderer.n_rotating_frames)
        if not args.timing_only and not heldout_names:
            raise ValueError('Author orbit quality evaluation requires at least one held-out view')
    else:
        definitions = cameras(path=args.cameras, resolution=args.resolution)
        train_names = ('top', 'side', 'three_quarter', 'logo_closeup')
        heldout_names = ('heldout_left', 'heldout_right')
    (args.output / 'camera_sequence.json').write_text(json.dumps(
        dict(protocol=args.camera_protocol, training=train_names, heldout=heldout_names,
             definitions=definitions), indent=2) + '\n')
    camera_config = OmegaConf.to_container(cfg.renderer.camera_config, resolve=True)
    camera_config.update(img_width=args.resolution, img_height=args.resolution, near_clip=args.near)
    if camera_config['camera_type'] != 'perspective':
        raise ValueError('Matched center rays require a perspective sensor')
    triangles = raster.vertices[raster.faces.long()]
    if args.hks_lighting == 'mitsuba-environment':
        emitter = cfg.renderer.emitter_config
        if emitter.envmap_path is not None or cfg.renderer.mitsuba_mesh_config.twosided:
            raise ValueError('Mitsuba-environment lighting requires a constant emitter and a one-sided mesh')
        response = integrate_principled_environment(mi) * float(emitter.radiance)
        lighting = dict(mode='constant_environment',
                        response_table=torch.tensor(response, device=raster.vertices.device))
        vertex_normals = torch.tensor(np.asarray(data.mesh.vertex_normals), dtype=raster.vertices.dtype,
                                      device=raster.vertices.device)
        normals = None
    else:
        lighting = dict(mode='ggx', roughness=.112565)
        vertex_normals = None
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
                    light_normal=None if vertex_normals is not None else normals[kept_faces])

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
    train_frames = [prepare_frame(name, i, training=True) for i, name in enumerate(train_names)]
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
                   for i, name in enumerate(heldout_names)]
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
        vertices = raster.faces.long()[fids.long()]
        positions = (raster.vertices[vertices] * bc[:, :, None]).sum(1)
        shading_normals = ((vertex_normals[vertices] * bc[:, :, None]).sum(1)
                           if vertex_normals is not None else frame['light_normal'])
        batch = dict(face_id=fids, bary=bc, _camera_device=True, _camera_ids=selected,
                     _camera_bary=bary, _camera_pixels=pixels, lighting_normal=shading_normals,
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
        image = rgb.new_zeros((args.resolution**2, 3))
        image[frame['pixels']] = rgb
        save_bitmap(label, frame['name'], display_rgb(image.reshape(args.resolution, args.resolution, 3)))

    def display_rgb(image):
        srgb = torch.where(image <= .0031308, 12.92*image, 1.055*image.pow(1/2.4)-.055)
        return (255*srgb.clamp(0, 1)).round().byte().cpu()

    def save_bitmap(label, view, pixels):
        from PIL import Image
        Image.fromarray(pixels.numpy()).save(args.output / f'{label}_{view}.png')

    @torch.no_grad()
    def render_author_mitsuba(trainer, *, target=False):
        from hktex.rendering.uv_texture_renderer import UVTextureRenderer

        sync()
        started = time.perf_counter()
        renderer = (UVTextureRenderer(OmegaConf.to_container(cfg.renderer, resolve=True))
                    if target else trainer._get_renderer())
        mesh = (renderer.mesh_to_mitsuba(trainer.gt_mesh) if target else
                renderer.mesh_to_mitsuba(data.mesh, trainer.model)[0])
        previous = None
        try:
            if not target:
                previous = trainer.model.inference_mode(True)
                trainer.prepare_knn()
            sync()
            setup_seconds = time.perf_counter() - started
            images, view_seconds = [], {}
            for frame in heldout:
                camera = frame['camera']
                started = time.perf_counter()
                # The original tiled renderer re-creates its camera on each crop.
                renderer.cfg.camera_config.img_width = camera['width']
                renderer.cfg.camera_config.img_height = camera['height']
                renderer.cfg.camera_config.fov = camera['fov_y_degrees']
                renderer.cfg.camera_config.near_clip = args.near
                renderer.change_camera_param(to_world=mi.ScalarTransform4f().look_at(
                    origin=camera['position'], target=camera['target'], up=camera['up']))
                image = renderer.render(mesh, denoise=True)
                bitmap = mi.Bitmap(image).convert(pixel_format=mi.Bitmap.PixelFormat.RGB,
                    component_format=mi.Struct.Type.UInt8, srgb_gamma=True)
                sync()
                view_seconds[frame['name']] = time.perf_counter() - started
                pixels = torch.from_numpy(np.array(bitmap, copy=True))
                images.append(pixels)
                save_bitmap('Full target' if target else 'Full Native', frame['name'], pixels)
        finally:
            renderer.flush_cache()
            if previous is not None:
                trainer.reset_knn()
                trainer.model.inference_mode(previous)
        return torch.stack(images), dict(setup_seconds=setup_seconds, view_render_seconds=view_seconds)

    @torch.no_grad()
    def render_author_hks(trainer):
        images, view_seconds = [], {}
        for i, frame in enumerate(heldout):
            sync()
            started = time.perf_counter()
            ids = frame['ids']
            pixels = torch.where(ids.view(-1) >= 0)[0]
            full = dict(frame, pixels=pixels)
            if normals is not None:
                full['light_normal'] = normals[ids.view(-1)[pixels].long()]
            foreground = predict_hks(trainer, full, i)
            sky = float(cfg.renderer.emitter_config.radiance)
            image = foreground.new_full((ids.numel(), 3), sky)
            image[pixels] = foreground
            bitmap = display_rgb(image.reshape(*ids.shape, 3))
            sync()
            view_seconds[frame['name']] = time.perf_counter() - started
            images.append(bitmap)
            save_bitmap('Full HKS', frame['name'], bitmap)
        return torch.stack(images), dict(setup_seconds=0., view_render_seconds=view_seconds)

    def score_author_images(trainer, images, targets, timing):
        from hktex.utils.metrics import compute_all_image_metrics

        started = time.perf_counter()
        pred, target = images.float() / 255., targets.float() / 255.
        metrics = compute_all_image_metrics(pred, target)
        metrics['mse'] = (pred - target).square().mean().item()
        if not all(math.isfinite(v) for v in metrics.values()):
            raise RuntimeError(f'Nonfinite full-image metrics: {metrics}')
        metric_seconds = time.perf_counter() - started
        # Measure the same two compressed formats as the authors without keeping checkpoints.
        with TemporaryDirectory() as folder:
            torch_kib, numpy_kib = trainer.save_model(str(Path(folder) / 'model.pt'))
        return dict(**timing, metric_seconds=metric_seconds, metrics=metrics,
                    torch_kib=torch_kib, numpy_kib=numpy_kib)

    if cfg.trainer.use_hdr:
        raise ValueError('The HKS arm mirrors only the clipped (use_hdr=false) native loss')
    tone_map = bool(cfg.trainer.use_linear_gamma_space)

    def loss_space(x):
        """Torch copy of MitsubaRayTrainer's loss transform: clip, then the optional log/gamma tone-map."""
        # --hks-loss-floor: the author tone-map has an infinite slope at exactly 0, which the
        # noise-free HKS output reaches once a colour is projected to 0 (native's path-traced
        # radiance rarely does). A floor changes the function only below that radiance.
        x = x.clamp(args.hks_loss_floor, 1.)
        if not tone_map:
            return x
        eps = 1e-6
        v = (torch.log(x * float(1 << 16) + eps) - math.log(eps)) / (math.log(1. + eps) - math.log(eps))
        return 1.055 * v.pow(1. / 2.4) - .055

    if tone_map:
        from hktex.utils.color import linear_to_gamma_dr, to_log_dr
        probe = torch.linspace(0., 1., 4097, device='cuda')
        reference = linear_to_gamma_dr(to_log_dr(mi.TensorXf(probe) * (1 << 16))).torch()
        # Exactly 0 differs by ~8e-4: drjit leaves a float32 rounding residue in log(x+eps)-log(eps),
        # which the steep gamma power amplifies. From 1e-5 up both agree to float32 rounding.
        resolved = probe >= 1e-5
        mismatch = (loss_space(probe) - reference)[resolved].abs().max().item()
        if not mismatch <= 1e-5:
            raise RuntimeError(f'HKS loss transform differs from the native drjit transform by {mismatch:.3g}')
        print(f'Loss space: author log/gamma tone-map in both arms (torch vs drjit max diff {mismatch:.2g} for x >= 1e-5; '
              f'at x = 0: {loss_space(probe[:1]).item():.5f} vs {reference[0].item():.5f})', flush=True)

    def hks_train(trainer, evaluate):
        evaluate(trainer, 0)
        for step in range(args.iterations):
            trainer.update = step + 1
            trainer.profile_state.step_index = step
            pool, indices = training_sample(step)
            frame = dict(pool)
            for key in ('pixels', 'target', 'raster_hit_faces', 'raster_hit_points'):
                frame[key] = pool[key][indices]
            if pool['light_normal'] is not None:
                frame['light_normal'] = pool['light_normal'][indices]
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
            # Same per-ray L1 as native (dot(err, 1), mean) on the same clipped/tone-mapped values.
            predicted, target = loss_space(rgb), loss_space(frame['target'])
            loss = (predicted - target).abs().sum(dim=1).mean()
            torch._assert_async(torch.isfinite(loss), 'Nonfinite HKS training loss')
            # Use the original first-hit statistics and density controllers in both arms.
            if custom is None and trainer.has_density_controllers:
                stats = trainer._ray_topk_from_first_hits(frame['raster_hit_points'], frame['raster_hit_faces'])
                contributions, top, weights, kernel_info = stats
                for controller in trainer.density_controllers:
                    controller.pre_backward_step(step=step, rendered_colours=predicted.detach(),
                        gt_colours=target, kernel_contributions=contributions,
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
    target_noise = None
    if heldout:
        # Monte Carlo noise floor: re-render each held-out target with another seed. Two
        # independent renders differ by 2*sigma^2 in MSE; native predictions (traced at the
        # same spp) carry about sigma^2 of extra MSE that the noise-free HKS output does not.
        squared, elements = 0., 0
        for i, frame in enumerate(heldout):
            again = trace_frame(native, native.gt_scene, frame['ray_batch'], args.seed + 30000 + i)
            squared += (again - frame['target']).square().sum().item()
            elements += again.numel()
        pair_mse = squared / elements
        target_noise = dict(spp=args.target_spp, independent_render_pair_mse=pair_mse,
                            independent_render_pair_psnr_db=-10 * math.log10(max(pair_mse, 1e-16)),
                            per_render_noise_variance=pair_mse / 2,
                            scope='Held-out targets re-rendered with a different seed; native evaluation renders use the same spp')
        print(f"Target noise floor: render-pair PSNR {target_noise['independent_render_pair_psnr_db']:.2f} dB "
              f"(per-render variance {pair_mse / 2:.3g})", flush=True)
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
    # --skip-native: diagnostic only (same targets, initial model and schedule; no comparison).
    results = {} if args.skip_native else {'Original Mitsuba HKTex': run_arm('Native', native, predict_native, native_train)}
    author_images = None
    if args.author_image_metrics:
        print('Rendering final full-frame Mitsuba targets and native predictions.', flush=True)
        targets, target_timing = render_author_mitsuba(native, target=True)
        images, native_timing = render_author_mitsuba(native)
        author_images = dict(target=target_timing, methods={
            'Original Mitsuba HKTex': score_author_images(native, images, targets, native_timing)})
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
        surface_options=dict(surface_adapter='direct', support_domain=args.hks_support_domain, support_cap=0,
                             corner_evaluation='shared' if args.hks_support_domain == 'footprint' else 'parallel',
                             footprint_tau=.01, footprint_rgb_tol=1e-3, footprint_weight_floor=0., footprint_rank_prune=False,
                             max_buffer_mib=args.max_buffer_mib, max_contributions=args.max_contributions, lighting=lighting))
    hks.density_events, hks.previous_kernel_count = [], hks.model.model.N_sources
    if args.independent_density:
        from hktex_splatting.training.density_controllers import HksDensity
        hks.custom_density = HksDensity(SimpleNamespace(
            model=hks.model.model, mesh=hks.mesh, optimizers=hks.optimizers))
    sync()
    hks_setup_seconds = time.perf_counter() - hks_setup_start
    results['Lit HKS'] = run_arm('HKS', hks, predict_hks, lambda evaluate: hks_train(hks, evaluate))
    # Record which support engine actually ran (after training, so timing/state are untouched).
    # The optimized adapter returns a contribution tape without 'support'; surface_forward
    # stores the renderer's real support stats on the trainer as camera_selector_stats.
    with torch.no_grad():
        hks.hks.camera_selector_stats = None
        predict_hks(hks, heldout[0] if heldout else train_frames[0], 0)
    hks_support = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                   for k, v in (getattr(hks.hks, 'camera_selector_stats', None) or {}).items()}
    hks.reset_knn()
    expected_backend = 'kernel_footprint' if args.hks_support_domain == 'footprint' else None
    if expected_backend and hks_support.get('backend') != expected_backend:
        raise RuntimeError(f'HKS arm ran support backend {hks_support.get("backend")!r}, expected {expected_backend!r}')
    print(f'HKS support engine: {hks_support}', flush=True)
    if author_images is not None:
        print('Rendering final full-frame HKS predictions.', flush=True)
        images, hks_timing = render_author_hks(hks)
        author_images['methods']['Lit HKS'] = score_author_images(hks, images, targets, hks_timing)
    metrics = dict(gpu=torch.cuda.get_device_name(), protocol=vars(args), setup_seconds=setup_seconds,
                   hks_setup_seconds=hks_setup_seconds, native_training_spp=cfg.trainer.grad_spp,
                   learning_rate_schedule=schedule, hks_support=hks_support, target_noise=target_noise,
                   loss_space=dict(mode=args.loss_space, author_tone_map=tone_map, clipped=True),
                   native_evaluation_spp=args.target_spp,
                   initial_state_sha256=initialization, shared_targets_sha256=supervision,
                   frames=[dict(view=f['name'], **f['alignment'])
                           for f in train_frames + heldout], methods=results, profiles=profiles,
                   author_image_metrics=author_images)
    (args.output / 'metrics.json').write_text(json.dumps(metrics, indent=2, default=str) + '\n')
    report = args.output / 'comparison.md'
    write_report(report, args, setup_seconds, results, frames=metrics['frames'], profiles=profiles,
                 author_images=author_images)
    with report.open('a') as stream:
        stream.write('\n### Verification\n\n'
            f"HKS support engine (`--hks-support-domain {args.hks_support_domain}`): `{json.dumps(hks_support, sort_keys=True)}`.\n\n"
            f"Native: original `{cfg.trainer.base_integrator}` integrator, max depth {cfg.trainer.integrator_max_depth}, "
            f"{cfg.trainer.grad_spp} gradient samples per ray; held-out predictions traced at {args.target_spp} spp (HKS output is noise-free).\n\n"
            f"Loss (both arms): per-ray L1 on clipped RGB{' after the author log/gamma tone-map' if tone_map else ' in linear space'} "
            f"(`--loss-space {args.loss_space}`). Initial kernels: {args.kernels}; {args.iterations} updates.\n\n"
            + (f"Target Monte Carlo noise floor: independent render pair PSNR {target_noise['independent_render_pair_psnr_db']:.2f} dB "
               f"(per-render variance {target_noise['per_render_noise_variance']:.3g}); native held-out MSE includes about one such variance.\n"
               if target_noise else ''))
    print(f'RAY_TRAINING_REPORT={report.resolve()}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/multiview_hktex_knn_ray_small.yaml')
    parser.add_argument('--renderer-config', type=Path, default=ROOT / 'configs/render_ray.yaml')
    parser.add_argument('--mesh', type=Path, default=ROOT / 'data/converse/prepared/converse__free.glb')
    parser.add_argument('--camera-protocol', choices=('author-orbit', 'recorded'),
        help='Use a seeded pool from the upstream camera sampler (default) or recorded views.')
    parser.add_argument('--cameras', type=Path, help='Recorded camera JSON for replaying an earlier comparison.')
    parser.add_argument('--orbit-train-views', type=int, help='Defaults to the original camera batch size.')
    parser.add_argument('--orbit-heldout-views', type=int, help='Defaults to the original rotating-frame count.')
    parser.add_argument('--resolution', type=int, default=64)
    parser.add_argument('--kernels', type=int, default=1000,
        help='Initial kernels (overrides n_sources). The upstream multiview_hktex_knn_ray_small.yaml uses 5000.')
    parser.add_argument('--iterations', type=int, default=8,
        help='Optimizer updates. The upstream small ray config trains 60 epochs x 64 updates = 3840; its '
             'density-control steps are absolute, so only 3840 reproduces their schedule unscaled.')
    parser.add_argument('--batch-rays', type=int, default=128,
        help='Maximum shared foreground pixels per training update; held-out frames use all shared pixels.')
    parser.add_argument('--eval-every', type=int, default=4)
    parser.add_argument('--eval-batch-rays', type=int, default=256)
    parser.add_argument('--profile-start', type=int, default=0, help='Zero-based first profiled update.')
    parser.add_argument('--profile-steps', type=int, default=0, help='Diagnostic profiling window length.')
    parser.add_argument('--target-spp', type=int, default=32)
    parser.add_argument('--target-psnr', type=float, default=20.)
    parser.add_argument('--author-image-metrics', action='store_true',
        help='Also evaluate full sRGB images with the original HKTex metric functions and inference renderer.')
    parser.add_argument('--hks-lighting', choices=('mitsuba-environment', 'directional-ggx'),
        default='mitsuba-environment', help='Match the constant Mitsuba emitter or replay the older directional shader.')
    parser.add_argument('--timing-only', action='store_true',
        help='Time training updates without held-out evaluation. Report projection mismatches as warnings.')
    parser.add_argument('--independent-density', action='store_true',
        help='Use original density control for Mitsuba and the HKS residual/cost policy for lit HKS.')
    parser.add_argument('--boundary-stop', action='store_true',
        help='Stop geodesic updates at mesh boundaries in both arms.')
    parser.add_argument('--hks-loss-floor', type=float, default=0.,
        help='Lower clip of the HKS loss input (0 = exactly the native transform).')
    parser.add_argument('--max-buffer-mib', type=int, default=2048, help='HKS scratch budget (MiB)')
    parser.add_argument('--max-contributions', type=int, default=67108864, help='HKS pixel-contribution budget')
    parser.add_argument('--skip-native', action='store_true',
        help='Diagnostic: train only the HKS arm on the shared targets/initial model. Not a comparison.')
    parser.add_argument('--loss-space', choices=('author', 'linear'), default='author',
        help="author: keep the config's use_linear_gamma_space (the upstream ray configs log/gamma tone-map "
             'prediction and target before L1, in both arms); linear: plain L1 on clipped linear RGB.')
    parser.add_argument('--hks-support-domain', choices=('spectral', 'footprint'), default='spectral',
                        help='footprint: kernel-driven Heat-Kernel Splatting with the splat-128 settings '
                             '(tau 0.01, no weight floor, shared corners); spectral: pixel-driven KNN-50')
    parser.add_argument('--near', type=float, default=.01)
    parser.add_argument('--seed', type=int, default=0)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    parser.add_argument('--output', type=Path, default=ROOT / 'experiments' / f'ray_training_{stamp}')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.camera_protocol is None:
        args.camera_protocol = 'recorded' if args.cameras is not None else 'author-orbit'
    if args.camera_protocol == 'recorded':
        if args.cameras is None:
            args.cameras = ROOT / 'data/converse/cameras.json'
        if args.orbit_train_views is not None or args.orbit_heldout_views is not None:
            parser.error('Orbit view counts require --camera-protocol author-orbit')
    elif args.cameras is not None:
        parser.error('--cameras requires --camera-protocol recorded')
    if any(count is not None and count < 1 for count in (args.orbit_train_views, args.orbit_heldout_views)):
        parser.error('Orbit view counts must be positive')
    if min(args.resolution, args.kernels, args.iterations, args.batch_rays, args.eval_every,
           args.eval_batch_rays, args.target_spp) < 1:
        parser.error('Resolution, kernels, updates, batch rays, evaluation interval and target SPP must be positive')
    if args.profile_start < 0 or args.profile_steps < 0 or (
            args.profile_steps and args.profile_start + args.profile_steps > args.iterations):
        parser.error('The profile window must fit within the training updates')
    if args.profile_steps and args.timing_only:
        parser.error('Use a separate diagnostic profile without --timing-only')
    if args.author_image_metrics and (args.timing_only or args.resolution < 176):
        parser.error('Full-image metrics require resolution >=176 for MS-SSIM and held-out evaluation')
    if not math.isfinite(args.target_psnr) or not 0 < args.near < math.inf:
        parser.error('PSNR must be finite and the near plane must be finite and positive')
    if args.independent_density and args.kernels >= 5000:
        parser.error('The HKS policy needs fewer than 5000 initial kernels to leave room for densification')
    for source in (args.config, args.renderer_config, args.mesh, args.cameras):
        if source is None:
            continue
        if not source.is_file():
            parser.error(f'Missing input {source}')
    if args.execute:
        execute(args)
    else:
        print(json.dumps(dict(protocol='fixed_camera_ray_training', gpu_started=False, **vars(args)),
                         indent=2, default=str))


if __name__ == '__main__':
    main()
