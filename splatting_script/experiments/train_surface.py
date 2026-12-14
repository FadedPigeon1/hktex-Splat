"""Compare native HKTex and HKS adaptive training without editing original HKTex.

Preview is standard-library only. Explicit execution uses fresh CUDA workers,
the inherited original optimisation loop, density controllers and optimizers.
Surface samples or rasterized camera pixels supervise both methods. Artifacts
are retained for verification.
"""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
import re
from pathlib import Path
import sys
import time
import traceback

from hktex_splatting.utils.experiment_io import ROOT, CAMERAS, configure_cache, gpu_guard


_PRESETS = {
    'compare-128': dict(
        backend='both', resolution=128, kernels=5000, iterations=5000, seed=0,
        config_overlay=ROOT/'splatting_script/configs/converse_boundary_stop.yaml',
        supervision='camera', raster_backend='nvdiffrast', target_sampling='gpu',
        hks_raster_io='fused',
        visibility='fresh', shared_initial_model=True, surface_adapter='direct',
        support_domain='spectral', corner_evaluation='parallel',
        max_buffer_mib=2048, max_contributions=67108864,
        lighting='ggx', material_roughness=.112565, allow_native_approximation=True,
        no_training_plots=True, verify_samples=1024),
}
# True kernel-driven splatting: identical recipe, footprint support instead of
# per-pixel spectral KNN. Each kernel decides its own triangle footprint. This is
# the measured fast configuration (tau=1e-2, no weight floor, shared corner heats).
_PRESETS['splat-128'] = dict(_PRESETS['compare-128'], support_domain='footprint', footprint_tau=1e-2,
                             footprint_weight_floor=0., corner_evaluation='shared')


def _preset_defaults(name, asset):
    """Expand a recorded comparison recipe; explicit CLI values still win.

    This only resolves arguments. It never prepares assets, initializes CUDA,
    or changes the original model/optimizer implementations.
    """
    defaults = dict(_PRESETS[name])
    defaults.update(asset=asset, config=ROOT/f'splatting_script/configs/{asset}_training.yaml',
                    cameras_file=CAMERAS if asset == 'converse' else ROOT/f'data/{asset}/cameras.json')
    return defaults


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024**2), b''): h.update(chunk)
    return h.hexdigest()


def sources():
    paths = [ROOT/'optimisation.py', ROOT/'interactive_density_knn.py', ROOT/'pyproject.toml']
    for folder in ('hktex', 'hktex_splatting', 'splatting_script'):
        paths.extend(p for p in (ROOT/folder).rglob('*') if p.suffix in ('.py', '.cu', '.cpp', '.h', '.hpp'))
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted(set(paths)) if p.is_file()}


def write(path, data):
    with Path(path).open('x') as stream: json.dump(data, stream, indent=2, allow_nan=False); stream.write('\n')


def geodesic_log_counts(path):
    """Whole-worker warning events; repetitions are not unique failed kernels."""
    path = Path(path)
    counts = [int(value) for value in re.findall(r'digeo failed for (\d+) sample',
              path.read_text(errors='replace'))] if path.is_file() else None
    return dict(warning_calls=len(counts) if counts is not None else None,
        failed_sample_events=sum(counts) if counts is not None else None,
        scope='Whole-worker log, including any setup/density calls; not unique kernels or an iteration failure rate')


def support_controls(args):
    """HKS support/approximation controls, recorded alike in the workflow, run controls and results."""
    return dict(corner_evaluation=args.corner_evaluation, support_domain=args.support_domain,
                footprint_tau=args.footprint_tau, footprint_rgb_tol=args.footprint_rgb_tol,
                footprint_weight_floor=args.footprint_weight_floor, footprint_rank_prune=args.footprint_rank_prune == 'on',
                allow_native_approximation=args.allow_native_approximation,
                max_initial_psnr_drop_db=args.max_initial_psnr_drop_db)


def initialization_policy(args):
    if not args.shared_initial_model: return 'independent-replay'
    return 'shared-camera-initial-model' if args.supervision == 'camera' else 'shared-kernel-placement'


def lighting_settings(args):
    """Shared explicit-light controls; no learned illumination or hidden defaults."""
    settings = dict(mode=args.lighting, direction=list(args.light_direction),
                ambient=args.light_ambient, intensity=args.light_intensity,
                roughness=args.material_roughness, specular=args.material_specular,
                backend=args.lighting_backend)
    if getattr(args, 'view_dependence', 'off') != 'off':
        # Only view-dependent runs carry the key, so other settings hashes are unchanged.
        settings['view_dependence'] = args.view_dependence
    if getattr(args, 'learn_lighting', 'off') == 'on':
        # Sky SH and light intensities estimated per training preset; directions/shadows known
        # unless --learn-light-geometry on (then learned, with shadows re-traced).
        settings.update(learn=True, learning_rate=args.lighting_lr, sky_l2_weight=args.lighting_sky_l2, warmup=args.lighting_warmup,
                        albedo_l1_weight=args.albedo_l1)
        if getattr(args, 'learn_light_geometry', 'off') == 'on':
            # Sun directions / lamp positions learned too; shadows re-traced from the estimate.
            settings.update(learn_geometry=True, init=args.light_init, init_deg=args.light_init_deg, init_offset=args.light_init_offset,
                            init_seed=args.light_init_seed, geometry_learning_rate=args.light_geometry_lr,
                            visibility_refresh=args.visibility_refresh, prt_transfer=str(args.prt_transfer.resolve()))
        if getattr(args, 'material', 'lambert') == 'principled':
            # Only principled runs carry these keys, so lambert controls hashes are unchanged.
            settings.update(material='principled', learn_material=args.learn_material == 'on',
                            learn_metallic=args.learn_metallic == 'on', material_diffuse=args.material_diffuse,
                            material_learning_rate=args.material_lr,
                            material_init=dict(roughness=args.material_init_roughness, metallic=args.material_init_metallic,
                                               specular=args.material_init_specular),
                            prt_transfer=str(args.prt_transfer.resolve()),
                            light_geometry='learned' if getattr(args, 'learn_light_geometry', 'off') == 'on' else 'true (frozen)')
            # Only runs with these options carry the keys, so other controls hashes are unchanged.
            channels = material_channel_list(args)
            if channels:
                settings.update(material_channels=channels,
                                material_source='injected from '+str(Path(args.material_inject).resolve()) if getattr(args, 'material_inject', None)
                                else 'field raw channels (batch material_raw)')
            if getattr(args, 'shading_spp', 1) != 1 or getattr(args, 'interreflect', 'off') == 'on':
                settings.update(shading=dict(subpixel_rays=args.shading_spp**2, interreflect=args.interreflect == 'on'))
            if getattr(args, 'env_map', None):
                height, width = env_map_size(args.env_map)
                settings.update(env_map=dict(height=height, width=width, learning_rate=args.env_map_lr if args.env_map_lr is not None
                                             else args.lighting_lr, smooth_weight=args.env_map_smooth, l2_weight=args.env_map_l2,
                                             threshold=args.env_map_threshold, eval_resolution=args.env_map_eval_resolution))
    return settings


def env_map_size(text):
    """'32x64' -> (32, 64)."""
    height, width = (int(x) for x in str(text).lower().split('x'))
    return height, width


def material_channel_list(args):
    from hktex_splatting.training.material_channels import parse_channels
    return list(parse_channels(args.material_channels))


def lighting_target(args):
    if args.lighting == 'none': return 'original unlit texture RGB'
    if args.lighting == 'precomputed' and getattr(args, 'material', 'lambert') == 'principled':
        return 'Offline linear radiance targets. '+lighting_scope(args)
    if args.lighting == 'precomputed' and getattr(args, 'learn_light_geometry', 'off') == 'on':
        return ('precomputed lit linear radiance targets (offline renders); model output is linear albedo; rendered = albedo * '
                '(sky transfer @ learned sky + learned lights with learned directions/positions and re-traced shadows)')
    if args.lighting == 'precomputed' and getattr(args, 'learn_lighting', 'off') == 'on':
        return 'precomputed lit linear radiance targets (offline renders); model output is linear albedo; rendered = albedo * (shading basis @ learned per-preset lighting)'
    if args.lighting == 'precomputed':
        return 'precomputed lit linear radiance targets (offline renders); model output is linear albedo; rendered = albedo * per-pixel shading'
    return 'known-light analytic shading of original texture; not captured or ray-traced ground truth'


def lighting_scope(args):
    if args.lighting == 'none': return 'Unlit RGB.'
    if args.lighting == 'precomputed' and getattr(args, 'material', 'lambert') == 'principled':
        settings = lighting_settings(args)
        sky = 'environment map' if args.env_map else 'sky SH'
        return ('Principled material with a base colour field. Per-pixel overrides: '
                + ', '.join(settings.get('material_channels', [])) + ' (' + settings.get('material_source', 'global material') + '). '
                + 'Per training preset '+sky+' and lights ('+('learned geometry, shadows re-traced' if args.learn_light_geometry == 'on'
                else 'light directions/positions fixed at the truth, shadows traced once')+'). Direct lights: exact GGX/Smith/Schlick; '
                'sky: PRT diffuse + split-sum glossy approximation (prefiltered sky, Karis DFG, Lagarde specular occlusion). '
                'Held-out presets are rendered with the learned material under their TRUE lighting; scalar-aligned and unaligned.')
    if args.lighting == 'precomputed' and getattr(args, 'learn_light_geometry', 'off') == 'on':
        return ('Learned lighting and light geometry: per training preset, sky SH (9x3), light intensities, sun directions and lamp '
                'positions are estimated jointly with the linear albedo; '
                + ('geometry starts from a ray-traced candidate search on the training images (light count/type given, '
                   'seed %d); ' % args.light_init_seed if args.light_init == 'search' else
                   'diagnostic start %g deg / %g bbox diagonals from the truth (seed %d); '
                   % (args.light_init_deg, args.light_init_offset, args.light_init_seed))
                + 'shadow rays are re-traced from the estimate every %d updates on the PRT mesh; sky transfer stays '
                'precomputed. Held-out presets use their ground-truth shading with the scale-aligned albedo.' % args.visibility_refresh)
    if args.lighting == 'precomputed' and getattr(args, 'learn_lighting', 'off') == 'on':
        return ('Learned lighting: per training preset, sky SH (9x3) and light intensities are estimated jointly with the linear albedo; '
                'light directions/positions, shadow masks and sky transfer are precomputed from the mesh. Albedo/lighting share a per-channel '
                'scale ambiguity; albedo and held-out relit metrics are reported after per-channel least-squares scale alignment to the albedo ground truth.')
    if args.lighting == 'precomputed':
        return 'Precomputed per-pixel shading multiplies the learned linear albedo (shared by both arms); linear radiance. Lighting is fixed input, not estimated.'
    return 'Shared analytic '+args.lighting+' lighting; linear radiance, known lights, no shadows or indirect light. Not ray traced.'


def lit_files(folders, splits, resolution, basis=False):
    """Hashes of every lit-dataset input a worker reads (transforms and arrays)."""
    files = {}
    for folder in folders:
        folder = Path(folder).resolve()
        for split in splits:
            for name in ['transforms_%s.json' % split]+['%s_%d_%s.npy' % (stem, resolution, split)
                                                       for stem in ('rgb_linear', 'alpha', 'shading')+(('shading_basis',) if basis else ())]:
                files[str(folder/name)] = sha256(folder/name)
        if basis: files[str(folder/'shading_basis.json')] = sha256(folder/'shading_basis.json')
        for path in (folder/'preset.json', folder/'envmap.npy', folder.parent/'material.json'):
            if path.is_file(): files[str(path)] = sha256(path)
        for split in splits:
            for path in (folder.parent/'material').glob('*_%d_%s.npy' % (resolution, split)):
                files[str(path)] = sha256(path)
    return files


def albedo_files(folder, resolution):
    folder = Path(folder).resolve()
    return {str(folder/n): sha256(folder/n) for n in ('albedo_%d_test.npy' % resolution, 'alpha_%d_test.npy' % resolution)}


def _srgb(x):
    import numpy as np
    return np.where(x <= .0031308, 12.92*x, 1.055*np.power(np.maximum(x, .0031308), 1/2.4)-.055)


def _image_metrics(pred, target, valid):
    """Pixel-weighted linear and sRGB-encoded PSNR on values clipped to [0, 1]."""
    import numpy as np
    raw = pred[valid].astype(np.float64) - target[valid].astype(np.float64)
    if not len(raw):
        return dict(pixels=0, linear_mse=None, srgb_mse=None, hdr_mse=None)
    p, t = np.clip(pred[valid], 0, 1), np.clip(target[valid], 0, 1)
    linear = float(np.square(p-t).mean())
    srgb = float(np.square(_srgb(p)-_srgb(t)).mean())
    return dict(pixels=int(valid.sum()), linear_mse=linear, srgb_mse=srgb, hdr_mse=float(np.square(raw).mean()))


def _psnr(mse):
    import numpy as np
    return None if not np.isfinite(mse) or mse <= 0 else float(-10*np.log10(mse))


def _aggregate(per_view):
    total = sum(r['pixels'] for r in per_view.values())
    if not total:
        raise ValueError('No valid foreground pixels for relighting evaluation')
    rows = [r for r in per_view.values() if r['pixels']]
    out = dict(pixels=total, views=len(per_view))
    out['hdr_rmse'] = (sum(r['hdr_mse'] * r['pixels'] for r in rows) / total)**0.5
    for key in ('linear', 'srgb'):
        mse = sum(r[key+'_mse']*r['pixels'] for r in rows)/total
        out[key+'_mse'], out[key+'_psnr_db'] = mse, _psnr(mse)
    out['psnr_db'] = out['srgb_psnr_db']
    return out


def _rotate_away(direction, degrees, rng):
    """Unit vector `degrees` away from `direction`, about a random perpendicular axis."""
    import numpy as np
    d = np.asarray(direction, np.float64); d = d/np.linalg.norm(d)
    while True:
        axis = np.cross(d, rng.normal(size=3))
        if np.linalg.norm(axis) > 1e-6: break
    axis /= np.linalg.norm(axis)
    angle = np.radians(degrees)
    return d*np.cos(angle)+np.cross(axis, d)*np.sin(angle)


def _fibonacci_sphere(count):
    import numpy as np
    i = np.arange(count)+.5
    y = 1-2*i/count; r = np.sqrt(1-y*y); phi = np.pi*(1+5**.5)*i
    return np.stack([r*np.cos(phi), y, r*np.sin(phi)], 1)


def search_light_geometry(views, hits, tracer, kinds, *, lower, upper, rng, samples=20000, directions=800):
    """Initial sun directions / lamp positions from the training images, without the truth.

    Only each preset's light count and types are given. Per preset, the luminance of sampled
    training pixels is fitted by a linear, albedo-free model [sky transfer (9) | light columns];
    lights are added greedily, each the candidate (directions on a sphere, lamp positions on a
    grid around the mesh) that most reduces the least-squares residual with a positive
    intensity, refined twice on a finer local grid. Shadows of every candidate are ray traced.
    Deterministic (float64 numpy, seeded sampling), so both arms start identically."""
    import numpy as np
    R, names = views.resolution, len(views.names)
    luminance = np.array([.2126, .7152, .0722])
    position = hits['position'].reshape(-1, 3).astype(np.float64)
    normal = hits['normal'].reshape(-1, 3).astype(np.float64)
    origin = hits['origin'].reshape(-1, 3).astype(np.float64)
    diagonal = float(np.linalg.norm(upper-lower))
    sphere = _fibonacci_sphere(directions)
    step = diagonal/6
    axes = [np.arange(lo-.6*diagonal, hi+.6*diagonal+1e-9, step) for lo, hi in zip(lower, upper)]
    grid = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
    margin = .1*(upper-lower)
    grid = grid[((grid < lower-margin) | (grid > upper+margin)).any(1)]
    found_directions, found_positions, report = [], [], []
    for p, preset in enumerate(views.presets):
        ks = np.flatnonzero(views.preset_index == p)
        cams = views.camera_index[ks]
        valid = ((views.alpha[ks] >= views.alpha_threshold) & hits['hit'][cams]).reshape(len(ks), -1)
        kk, pix = np.nonzero(valid)
        pick = rng.choice(len(kk), min(samples, len(kk)), replace=False)
        kk, pix = kk[pick], pix[pick]
        rows = cams[kk]*R*R+pix
        y = views.rgb.reshape(names, R*R, 3)[ks[kk], pix].astype(np.float64) @ luminance
        A = views.basis.reshape(names, R*R, -1)[ks[kk], pix, :9].astype(np.float64)
        x, n, o = position[rows], normal[rows], origin[rows]
        chosen_d, chosen_q, log = [], [], []
        for kind in kinds[p]:
            def column(candidate):
                light = (dict(type='directional', direction=candidate) if kind == 'directional'
                         else dict(type='point', position=candidate))
                visible = tracer(o, light).astype(np.float64)
                if kind == 'directional':
                    return visible*np.maximum(n @ candidate, 0)/np.pi
                v = candidate-x; d = np.linalg.norm(v, axis=1)
                return visible*np.maximum((n*v).sum(1)/d, 0)/(np.pi*d*d)
            Q, _ = np.linalg.qr(A)
            residual = y-Q @ (Q.T @ y)

            def gain(candidate):
                c = column(candidate)
                c = c-Q @ (Q.T @ c)
                den, num = c @ c, residual @ c
                return num*num/den if den > 1e-12 and num > 0 else -1.
            candidates = sphere if kind == 'directional' else grid
            scores = np.array([gain(c) for c in candidates])
            best, score = candidates[int(np.argmax(scores))], float(scores.max())
            spacing = np.radians(7.) if kind == 'directional' else step
            for _ in range(2):
                spacing /= 2
                if kind == 'directional':
                    t1 = np.cross(best, [0., 1., 0.] if abs(best[1]) < .9 else [1., 0., 0.]); t1 /= np.linalg.norm(t1)
                    t2 = np.cross(best, t1)
                    local = [best+spacing*(a*t1+b*t2) for a in (-1, 0, 1) for b in (-1, 0, 1)]
                    local = [c/np.linalg.norm(c) for c in local]
                else:
                    local = [best+spacing*np.array([a, b, c]) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
                s = np.array([gain(c) for c in local])
                if s.max() > score: best, score = local[int(np.argmax(s))], float(s.max())
            A = np.concatenate([A, column(best)[:, None]], 1)
            (chosen_d if kind == 'directional' else chosen_q).append(best)
            log.append(dict(type=kind, value=np.asarray(best).tolist(), residual_reduction=score/max(float(residual @ residual), 1e-30),
                            candidates=len(candidates)))
        found_directions.append([chosen_d.pop(0) if kind == 'directional' else np.zeros(3) for kind in kinds[p]])
        found_positions.append([chosen_q.pop(0) if kind == 'point' else np.zeros(3) for kind in kinds[p]])
        report.append(dict(preset=preset, samples=len(y), lights=log))
    return found_directions, found_positions, report


def load_true_preset(folder):
    """prt.load_preset, also for envmap-only presets (no sky_sh, no lights: zero SH sky, no lights)."""
    import numpy as np
    from splatting_script.relighting import prt
    try:
        return prt.load_preset(Path(folder)/'preset.json')
    except ValueError:
        if true_environment(folder) is None: raise
        return dict(sky_sh=np.zeros((9, 3)), lights=[])


def true_lights(folder):
    return load_true_preset(folder)['lights']


def attach_light_geometry(trainer, data, args):
    """Learnable sun directions / lamp positions for the learned lighting (both arms alike).

    Surface samples (position, shading normal, shadow-ray origin) come from the same
    relighting.prt ray casts that built the shading basis, on the PRT mesh in raw render
    space, for the train and test cameras. The truth is read only to place the seeded
    starting estimate --light-init-deg / --light-init-offset away from it, and for reports."""
    import numpy as np
    import torch
    from splatting_script.relighting import prt
    transfer = dict(np.load(args.prt_transfer))
    vertices, faces = transfer['vertices'].astype(np.float64), transfer['faces'].astype(np.int64)
    scene = prt.occlusion_scene(vertices, faces)

    def tracer(origins, light):
        (w, d), = prt.light_directions([light], origins)
        return ~prt.ray_test(scene, origins, w, None if light['type'] == 'directional' else .999*d)

    learned = trainer.learned_lighting
    device = learned.sky.device
    trainable = getattr(args, 'learn_light_geometry', 'on') == 'on'
    principled = getattr(args, 'material', 'lambert') == 'principled'
    split_hits = {}
    for views in (data.train_dataset.image_views, data._camera_evaluation_dataset.image_views):
        P = len(views.presets)
        if not (views.camera_index == np.arange(len(views.names))//P).all():
            raise RuntimeError('Lit views are not view-major; shadow refresh assumes k = camera*P + preset')
        hits = prt.light_visibility(vertices, faces, [], views.split, res=views.resolution,
                                    dataset=views.folders[0], normals=transfer['normals'])
        if hits['hit'].shape != (views.camera_count, views.resolution, views.resolution):
            raise RuntimeError('PRT camera geometry does not match the %s lit views' % views.split)
        # The stored sky columns are nonzero only where PRT hit: same cameras, same pixels.
        stray = (np.abs(views.basis[..., :9]).sum(-1) > 0) & ~hits['hit'][views.camera_index]
        if stray.mean() > 1e-4:
            raise RuntimeError('PRT surface samples disagree with the stored %s shading basis (%.3g%% pixels)'
                               % (views.split, 100*stray.mean()))
        hit_index = np.flatnonzero(hits['hit'].reshape(-1))
        split_hits[views.split] = hits
        views.light_geometry = dict(position=torch.as_tensor(hits['position'], device=device),
            normal=torch.as_tensor(hits['normal'], device=device),
            origin=hits['origin'].reshape(-1, 3)[hit_index].astype(np.float64),
            hit_index=torch.as_tensor(hit_index, device=device))
        if principled:
            # Direction towards the camera per pixel (raw space), for the view-dependent principled terms.
            cameras = np.stack([c['position'] for c in prt.load_cameras(views.split, views.folders[0])])
            view = np.where(hits['hit'][..., None], cameras[:, None, None, :]-hits['position'], 0.)
            views.light_geometry['view'] = torch.as_tensor(view.astype(np.float32), device=device)
            if getattr(args, 'shading_spp', 1) != 1 or getattr(args, 'interreflect', 'off') == 'on':
                sub = prt.subpixel_geometry(vertices, faces, views.split, views.resolution, args.shading_spp,
                                            dataset=views.folders[0], normals=transfer['normals'],
                                            interreflect=args.interreflect == 'on')
                views.light_geometry['sub'] = {key: torch.as_tensor(value, device=device) for key, value in sub.items()}
            if getattr(args, 'material_inject', None):
                # Diagnostic: GT per-pixel material as raw channels (camera-indexed, gathered like the target).
                raw = material_aov_raw(args.material_inject, views.split, views.resolution, material_channel_list(args))
                if raw.shape[:3] != (views.camera_count, views.resolution, views.resolution):
                    raise RuntimeError('Injected material AOVs %s do not match the %s views' % (raw.shape, views.split))
                views.light_geometry['material_raw'] = torch.as_tensor(raw, device=device)
    train_views = data.train_dataset.image_views
    rng = np.random.default_rng(args.light_init_seed)
    diagonal = float(prt.bbox_diagonal(vertices))
    mode = getattr(args, 'light_init', 'perturbed') if trainable else 'truth'
    kinds, directions, positions, search = [], [], [], None
    for folder, count in zip(train_views.folders, train_views.light_counts):
        lights = true_lights(folder)
        if len(lights) != count:
            raise RuntimeError('%s: preset.json lists %d lights, the basis %d' % (folder, len(lights), count))
        kinds.append([light['type'] for light in lights])  # count and type only, in search mode
        if mode == 'truth':  # known light geometry (principled material without --learn-light-geometry)
            directions.append([light['direction'] if light['type'] == 'directional' else np.zeros(3) for light in lights])
            positions.append([light['position'] if light['type'] == 'point' else np.zeros(3) for light in lights])
        if mode == 'perturbed':  # diagnostic: start a set distance from the truth
            directions.append([_rotate_away(light['direction'], args.light_init_deg, rng)
                               if light['type'] == 'directional' else np.zeros(3) for light in lights])
            positions.append([light['position']+args.light_init_offset*diagonal*(lambda u: u/np.linalg.norm(u))(rng.normal(size=3))
                              if light['type'] == 'point' else np.zeros(3) for light in lights])
    if mode == 'search':
        directions, positions, search = search_light_geometry(train_views, split_hits['train'], tracer, kinds,
            lower=vertices.min(0), upper=vertices.max(0), rng=rng)
    learned.enable_geometry(kinds, directions, positions, scale=diagonal)
    learned.tracer = tracer
    learned.geometry_trainable = trainable
    if trainable:
        rate = args.light_geometry_lr
        trainer._lighting_optimizer.add_param_group(dict(params=[learned.light_direction],
            name='learned_lighting.light_direction', lr=rate, base_lr=rate))
        trainer._lighting_optimizer.add_param_group(dict(params=[learned.light_position],
            name='learned_lighting.light_position', lr=rate*diagonal, base_lr=rate*diagonal))
    else:
        learned.light_direction.requires_grad_(False)
        learned.light_position.requires_grad_(False)
    for views in (train_views, data._camera_evaluation_dataset.image_views):
        learned.refresh_visibility(views)
    learned.refreshed_at = 0
    return dict(initial=learned.initial_geometry, bbox_diagonal=diagonal, init_mode=mode, search=search)


def material_aov(folder, split, resolution, channel):
    """GT per-pixel material AOV [V,R,R] (float64) from <folder>/<channel>_<R>_<split>.npy (channels averaged)."""
    import numpy as np
    value = np.load(Path(folder)/('%s_%d_%s.npy' % (channel, resolution, split))).astype(np.float64)
    return value.mean(-1) if value.ndim == 4 else value


def material_aov_raw(folder, split, resolution, channels, eps=1e-6):
    """[V,R,R,K] float32 raw channels whose sigmoid maps (LearnedLighting.pixel_material) give the GT AOVs."""
    import numpy as np
    from hktex_splatting.training.principled import ROUGHNESS_MIN, ROUGHNESS_MAX
    out = []
    for channel in channels:
        value = material_aov(folder, split, resolution, channel)
        if channel == 'roughness': value = (value-ROUGHNESS_MIN)/(ROUGHNESS_MAX-ROUGHNESS_MIN)
        u = np.clip(value, eps, 1-eps)
        out.append(np.log(u/(1-u)))
    return np.stack(out, -1).astype(np.float32)


def light_geometry_errors(learned, folders):
    """Per preset and light: learned vs true direction (degrees) or position (raw units, /bbox diagonal)."""
    import numpy as np
    report = {}
    for preset, folder in zip(learned.presets, folders):
        rows = []
        for light, start, truth in zip(learned.describe_geometry()[preset], learned.initial_geometry[preset],
                                       true_lights(folder)):
            if light['type'] == 'directional':
                angle = lambda a: float(np.degrees(np.arccos(np.clip(np.dot(a, truth['direction']), -1, 1))))
                rows.append(dict(type='directional', learned=light['direction'], initial=start['direction'],
                                 ground_truth=np.asarray(truth['direction']).tolist(),
                                 error_deg=angle(light['direction']), initial_error_deg=angle(start['direction'])))
            else:
                gap = lambda q: float(np.linalg.norm(np.asarray(q)-truth['position']))
                rows.append(dict(type='point', learned=light['position'], initial=start['position'],
                                 ground_truth=np.asarray(truth['position']).tolist(),
                                 error=gap(light['position']), initial_error=gap(start['position']),
                                 error_relative_to_bbox_diagonal=gap(light['position'])/learned.geometry_scale,
                                 initial_error_relative_to_bbox_diagonal=gap(start['position'])/learned.geometry_scale))
        report[preset] = rows
    return report


def material_truth(folders):
    """Ground-truth global material {roughness, metallic, specular} from <lit folder>/material.json (or its parent)."""
    import json as _json
    for folder in folders:
        for path in (Path(folder)/'material.json', Path(folder).parent/'material.json'):
            if path.is_file():
                found = {}
                def walk(node):
                    if isinstance(node, dict):
                        for key, value in node.items():
                            if key in ('roughness', 'metallic', 'specular') and isinstance(value, (int, float)) and key not in found:
                                found[key] = float(value)
                            else:
                                walk(value)
                walk(_json.loads(path.read_text()))
                return dict(found, source=str(path.resolve())) if found else None
    return None


def principled_material_report(learned, folders, scale):
    """Learned vs ground-truth global material; specular also in the albedo-aligned gauge (specular * c)."""
    values = learned.material_values()
    truth = material_truth(folders)
    out = dict(learned=values, initial=learned.initial_material, diffuse=learned.material['diffuse'],
               learn_metallic=learned.material['learn_metallic'], ground_truth=truth,
               aligned_specular=values['specular']*float(scale[0]), alignment_scale=float(scale[0]),
               scope='Global principled parameters (one per object). The base colour/specular/lighting share one scalar '
                     'gauge c (base*c ~ GT albedo, least squares); aligned_specular = specular * c.')
    if learned.material.get('channels'):
        out['global_values_overridden_by_material_pixels'] = list(learned.material['channels'])
    if truth:
        out['error'] = {key: values[key]-truth[key] for key in ('roughness', 'metallic', 'specular') if key in truth}
        out['initial_error'] = {key: learned.initial_material[key]-truth[key] for key in ('roughness', 'metallic', 'specular')
                                if key in truth}
        if 'specular' in truth: out['aligned_specular_error'] = out['aligned_specular']-truth['specular']
    return out


def true_environment(folder):
    """Ground-truth environment map [H,W,3] float64 (Mitsuba envmap convention, linear radiance as emitted) of a
    lit preset, or None for SH-sky presets. preset.json (or its 'preset' dict) names it under envmap/env_map/
    environment/envmap_file: a path (relative to the folder) or a dict with file/path/filename and optional scale."""
    import json as _json
    import numpy as np
    raw = _json.loads((Path(folder)/'preset.json').read_text())
    for node in (raw.get('preset', {}), raw):
        spec = next((node[k] for k in ('envmap_file', 'envmap', 'env_map', 'environment') if isinstance(node, dict) and node.get(k)), None)
        if spec is not None: break
    else:
        return None
    scale = 1.
    if isinstance(spec, dict):
        if spec.get('convention', 'mitsuba') not in ('mitsuba', 'mitsuba envmap, identity to_world'):
            raise ValueError('%s: unsupported envmap convention %r' % (folder, spec.get('convention')))
        scale = float(spec.get('scale', 1.))
        spec = next(spec[k] for k in ('file', 'path', 'filename', 'npy') if spec.get(k))
    path = Path(spec) if Path(spec).is_absolute() else Path(folder)/spec
    if path.suffix == '.npy':
        value = np.load(path)
    else:
        import imageio.v3 as iio
        value = iio.imread(path)
    value = np.asarray(value, np.float64)[..., :3]*scale
    if value.ndim != 3 or value.shape[1] != 2*value.shape[0]:
        raise ValueError('%s: envmap must be [H, 2H, 3], got %s' % (path, value.shape))
    return value


def material_ground_truth_pixels(folders, split, resolution, channels=('roughness', 'metallic', 'specular')):
    """{channel: [V,R,R]} GT per-pixel material AOVs found in the first folder (or its sibling material/ or albedo/)."""
    out = {}
    for channel in channels:
        for folder in folders:
            hits = [f for f in (Path(folder), Path(folder).parent/'material', Path(folder).parent/'albedo', Path(folder).parent)
                    if (f/('%s_%d_%s.npy' % (channel, resolution, split))).is_file()]
            if hits:
                out[channel] = material_aov(hits[0], split, resolution, channel)
                break
    return out


def principled_heldout_renderer(learned, lit_eval, albedo, truth, material_raw=None, eval_resolution=128):
    """render(folder, camera i, c) -> [R,R,3] float32: learned base colour*c and material (specular*c) under the
    folder's TRUE preset lighting (prt.load_preset), with the same principled shading model, sky transfer of the
    test views and shadow rays traced for the true lights. Presets with a GT envmap (true_environment) use it as
    the sky: diffuse from its SH projection, glossy from its GGX-prefiltered pyramid (static_pyramid on an
    eval_resolution x 2 eval_resolution grid, the same construction as the learned map's). material_raw [V,R,R,K]:
    learned per-pixel raw material channels (learned.material['channels']). c=None renders GT albedo + GT material
    (per-pixel AOVs where available, else material.json) instead."""
    import numpy as np
    import torch
    from splatting_script.relighting import prt
    from hktex_splatting.training.principled import principled_radiance, light_frames, static_pyramid, env_to_sh
    device = learned.sky.device
    g, R = lit_eval.light_geometry, lit_eval.resolution
    first = lit_eval.presets[0]
    cache = {}
    gt_material = material_truth(lit_eval.folders)
    gt_pixels = material_ground_truth_pixels(lit_eval.folders, 'test', R)

    def lighting(folder):
        key = str(folder)
        if key not in cache:
            preset = load_true_preset(folder)
            vis = torch.zeros(lit_eval.camera_count*R*R, len(preset['lights']), device=device)
            for l, light in enumerate(preset['lights']):
                vis[g['hit_index'], l] = torch.as_tensor(learned.tracer(g['origin'], light), device=device, dtype=vis.dtype)
            env = true_environment(folder)
            environment = None
            if env is not None:
                maps = torch.as_tensor(env, device=device)[None]
                preset = dict(preset, sky_sh=env_to_sh(maps)[0].cpu().numpy())
                environment = static_pyramid(maps, eval_resolution)
            cache[key] = (preset, vis.view(lit_eval.camera_count, R*R, len(preset['lights'])), environment)
        return cache[key]

    @torch.no_grad()
    def render(folder, i, c):
        preset, vis, environment = lighting(folder)
        k = lit_eval.index[lit_eval.name(first, i)]
        position = g['position'][i].reshape(-1, 3).double()
        normal = g['normal'][i].reshape(-1, 3).double()
        view = g['view'][i].reshape(-1, 3).double()
        hit = normal.norm(dim=-1) > 0
        transfer = torch.as_tensor(lit_eval.basis[k][..., :9], device=device).reshape(-1, 9).double()
        sky = torch.as_tensor(preset['sky_sh'], device=device).double().expand(len(position), 9, 3)
        w, e = light_frames(preset['lights'], position)
        if learned.material.get('channels'):
            raw = None if material_raw is None else torch.as_tensor(material_raw[i], device=device).reshape(R*R, -1)
            r, m, s = (t.detach().double() for t in learned.pixel_material(raw, device))
        else:
            r, m, s = (t.detach().double() for t in learned.material_tensors())
        if c is not None:
            c = torch.as_tensor(np.broadcast_to(np.asarray(c, np.float64), (3,)).copy(), device=device)
        if c is None:
            if truth is None or not (gt_material or gt_pixels): raise RuntimeError('GT render needs albedo and material.json/AOVs')
            base = torch.as_tensor(truth[i], device=device).reshape(-1, 3).double()
            r, m, s = (torch.as_tensor(gt_pixels[key][i], device=device).reshape(-1).double().clamp(.02 if key == 'roughness' else 0, 1)
                       if key in gt_pixels else
                       torch.tensor(float((gt_material or {}).get(key, default)), device=device, dtype=torch.float64)
                       for key, default in (('roughness', .5), ('metallic', 0.), ('specular', .5)))
        else:
            base = torch.as_tensor(albedo[i], device=device).reshape(-1, 3).double()*c
            s = s*c.mean()
        sample = None
        if environment is not None:
            sampler, pyramid = environment
            index = torch.zeros(len(position), dtype=torch.long, device=device)
            sample = lambda d, roughness: sampler.sample(pyramid, index, d, roughness)  # noqa: E731
        if g.get('sub') is not None:
            from hktex_splatting.training.principled import supersampled_radiance
            rows = None
            if environment is not None:
                sampler, pyramid = environment
                rows = lambda S: (lambda d, roughness: sampler.sample(  # noqa: E731
                    pyramid, torch.zeros(len(d), dtype=torch.long, device=device), d, roughness))
            out = supersampled_radiance(base, {key: value[i] for key, value in g['sub'].items()}, transfer, sky, w, e,
                                        vis[i].double(), r, m, s, diffuse=learned.material['diffuse'], environment_rows=rows)
        else:
            out = principled_radiance(base, normal, view, transfer, sky, w, e, vis[i].double(), r, m, s,
                                      diffuse=learned.material['diffuse'], environment=sample)
        out = torch.where(hit[:, None], out, 0.)
        return out.reshape(R, R, 3).float().cpu().numpy()
    return render


def environment_report(learned, folders, scale, directory, eval_resolution=128):
    """Learned environment (divided by the gauge c) vs the truth per training preset: GT envmap (true_environment)
    or the preset's SH sky, compared on the learned grid (GT area-downsampled) as radiance and log radiance, and
    after GGX prefiltering at a few roughness values (sampled on the learned grid directions)."""
    import numpy as np
    import torch
    from hktex_splatting.training.principled import env_grid, env_from_sh, static_pyramid
    device = learned.log_env.device
    H, W = learned.environment['height'], learned.environment['width']
    d, omega = env_grid(H, W, torch.float64, device)
    def relative_error(a, b, weight):
        energy = (b.square()*weight).sum()
        return float((((a-b).square()*weight).sum()/energy).sqrt()) if energy > 0 else None

    maps = learned.environment_maps().detach().double()/float(np.mean(scale))
    np.save(directory/'environment_learned.npy', maps.cpu().numpy().astype(np.float32))
    report = {}
    for p, (preset, folder) in enumerate(zip(learned.presets, folders)):
        env = true_environment(folder)
        if env is not None:
            gt_full = torch.as_tensor(env, device=device)[None]
            gt = static_pyramid(gt_full, H, W)[1][0]
            source = 'GT envmap (area-downsampled to the learned grid)'
        else:
            gt_full = env_from_sh(torch.as_tensor(load_true_preset(folder)['sky_sh'], device=device)[None], H, W)
            gt = gt_full
            source = 'GT SH sky evaluated on the learned grid'
        mine = maps[p:p+1]
        wgt = omega[None, ..., None]
        rel = relative_error(mine, gt, wgt)
        log_rmse = float(((mine.clamp_min(1e-6).log()-gt.clamp_min(1e-6).log()).square()*wgt).sum().div(wgt.sum()*3).sqrt())
        row = dict(source=source, relative_l2=rel, log_rmse=log_rmse,
                   mean_radiance_learned=mine.mean((0, 1, 2)).tolist(), mean_radiance_gt=gt.mean((0, 1, 2)).tolist(),
                   prefiltered_relative_l2={})
        index = torch.zeros(H*W, dtype=torch.long, device=device)
        s_gt, pyr_gt = static_pyramid(gt_full, max(H, eval_resolution)) if env is not None else static_pyramid(gt_full, H, W)
        s_me, pyr_me = static_pyramid(mine, H, W)
        for roughness in (.05, .1, .2, .3, .5):
            r = torch.tensor(roughness, dtype=torch.float64, device=device)
            a = s_me.sample(pyr_me, index, d.reshape(-1, 3), r)
            b = s_gt.sample(pyr_gt, index, d.reshape(-1, 3), r)
            ww = omega.reshape(-1, 1)
            row['prefiltered_relative_l2']['roughness_%.2f' % roughness] = relative_error(a, b, ww)
        np.save(directory/('environment_gt_%s.npy' % preset), gt[0].cpu().numpy().astype(np.float32))
        report[preset] = row
    return dict(presets=report, gauge_c=float(np.mean(scale)), files=str(directory),
                scope='Learned environment / c (c: base-colour gauge) vs ground truth, solid-angle weighted; prefiltered rows '
                      'compare GGX-prefiltered lookups (learned map on its own grid, GT on max(learned, eval) resolution) at '
                      'every learned-grid direction')


def material_pixel_report(learned, material_raw, covered, lit_eval, threshold):
    """Per-pixel material (learned channels; globals as constants) vs GT AOVs on the test cameras: MAE / RMSE / bias
    over valid pixels (rasterized AND alpha >= threshold in the first preset)."""
    import numpy as np
    import torch
    R = lit_eval.resolution
    gt = material_ground_truth_pixels(lit_eval.folders, 'test', R)
    raw = torch.as_tensor(material_raw.reshape(-1, material_raw.shape[-1]))
    with torch.no_grad():
        values = [t.detach().double().cpu() for t in learned.pixel_material(raw.to(learned.sky.device))]
    first = lit_eval.presets[0]
    valid = covered & np.stack([lit_eval.alpha[lit_eval.index[lit_eval.name(first, i)]] >= threshold
                                for i in range(lit_eval.camera_count)])
    out = {}
    for name, value in zip(('roughness', 'metallic', 'specular'), values):
        pred = (value.numpy().reshape(valid.shape) if value.dim() else np.full(valid.shape, float(value)))
        row = dict(per_pixel=name in learned.material['channels'], learned_mean=float(pred[valid].mean()))
        if name in gt:
            diff = pred[valid]-gt[name][valid]
            row.update(gt_mean=float(gt[name][valid].mean()), mae=float(np.abs(diff).mean()), rmse=float(np.sqrt((diff**2).mean())),
                       bias=float(diff.mean()))
        out[name] = row
    return dict(channels=out, valid_pixels=int(valid.sum()),
                scope='Test cameras; learned per-pixel channels (sigmoid of material_raw) or global values vs GT AOVs '
                      '<channel>_%d_test.npy (first lit folder / its albedo sibling); specular not gauge-aligned' % R)


def relighting_evaluation(trainer, forward, evaluations, lit_eval, heldout_folders, albedo_folder, directory,
                          png_views=3):
    """Relit and albedo quality from one albedo prediction per held-out (test) camera.

    The learned field's output is linear albedo. It is predicted once per test
    camera (shading set to one), then multiplied by each preset's shading and
    compared with that preset's target. Pixels: rasterized mesh, opaque in the
    first training preset's alpha AND in the compared image's alpha.
    """
    import numpy as np
    import torch
    from PIL import Image
    from hktex_splatting.training.image_targets import LitViews, albedo_arrays
    size, first = lit_eval.resolution, lit_eval.presets[0]
    albedo = np.zeros((lit_eval.camera_count, size, size, 3), np.float32)
    covered = np.zeros((lit_eval.camera_count, size, size), bool)
    learned = getattr(trainer, 'learned_lighting', None)
    channels = (learned.material or {}).get('channels') if learned is not None else None
    material_raw = np.zeros((lit_eval.camera_count, size, size, len(channels)), np.float32) if channels else None
    for view, batch in evaluations:
        if lit_eval.preset_of[view] != first: continue
        i = lit_eval.view_of[view]
        data = dict(batch, shading=torch.ones_like(batch['colour']))
        prediction = forward(trainer, data)  # the field's material hook (split_material) writes data['material_raw']
        pixels = batch['_camera_pixels'].detach().cpu().numpy()
        albedo[i].reshape(-1, 3)[pixels] = prediction.detach().float().cpu().numpy()
        covered[i].reshape(-1)[pixels] = True
        if channels:
            # Per-pixel raw material of this camera: injected rows (--material-inject) or the field's raw channels
            # (material_channels.split_material, run inside forward).
            raw = data.get('material_raw_injected', data.get('material_raw'))
            if raw is None:
                raise RuntimeError('Per-pixel material channels %s: no material_raw in the evaluation forward' % channels)
            material_raw[i].reshape(-1, len(channels))[pixels] = raw.detach().float().cpu().numpy()
    if not covered.any(axis=(1, 2)).all():
        raise RuntimeError('Relighting evaluation is missing albedo predictions for some test cameras')
    threshold = lit_eval.alpha_threshold
    scale = np.ones(3)
    truth = None
    if albedo_folder is not None:
        truth, truth_alpha = albedo_arrays(albedo_folder, 'test', size)
        if len(truth) != lit_eval.camera_count:
            raise ValueError('Albedo ground truth has %d test views; expected %d' % (len(truth), lit_eval.camera_count))
    principled = learned is not None and learned.material is not None
    scale_rgb = None
    if learned is not None and truth is not None:
        # Albedo*c with lighting/c renders identically: fit the per-channel c by least squares.
        valid = covered & (truth_alpha >= threshold)
        p_, g_ = albedo[valid].astype(np.float64), truth[valid].astype(np.float64)
        scale = (p_*g_).sum(0)/np.maximum((p_*p_).sum(0), 1e-20)
        if principled:
            # Principled: the coloured highlights fix the lighting colour, only one scalar gauge remains
            # (base*c, specular*c, lighting/c; exact up to Schlick's (1-F0) grazing term).
            scale_rgb = scale.copy()  # per-channel variant, reported as aligned_per_channel
            scale = np.full(3, (p_*g_).sum()/max((p_*p_).sum(), 1e-20))
        if not np.all(np.isfinite(scale) & (scale > 0)):
            raise ValueError('Cannot align lighting to albedo with a nonpositive or nonfinite scale')
    gt_bound = principled and truth is not None and bool(
        material_truth(lit_eval.folders) or material_ground_truth_pixels(lit_eval.folders, 'test', size))
    if principled:
        eval_resolution = int(((trainer.surface_options.get('lighting') or {}).get('env_map') or {}).get('eval_resolution', 128))
        heldout_render = principled_heldout_renderer(learned, lit_eval, albedo, truth, material_raw, eval_resolution)
    coefficients = learned.coefficients().detach().double().cpu().numpy() if learned is not None else None
    def learned_shading(views, k):
        # Learned coefficients (and learned light geometry, when enabled) on this view.
        return learned.view_shading(views, k).astype(np.float32)
    sets = [('training', lit_eval)]
    if heldout_folders:
        # Reload with the first training preset first: validates identical cameras.
        sets.append(('heldout', LitViews([lit_eval.folders[0], *heldout_folders], 'test', size, None,
                                         alpha_threshold=threshold, normalisation=(lit_eval.translation, lit_eval.scale))))
    png_dir = directory/'relighting'
    png_dir.mkdir()
    bound = {}
    def save_png(name, pred, target, valid):
        panels = [np.where(valid[..., None], _srgb(np.clip(x, 0, 1)), 0.) for x in (pred, target)]
        Image.fromarray((np.concatenate(panels, 1)*255+.5).astype(np.uint8)).save(png_dir/name)
    report = dict(primary_metric='srgb_psnr_db', reference_peak=1.,
        material=principled_material_report(learned, lit_eval.folders, scale) if principled else None,
        scope='Held-out test cameras; rendered prediction vs preset target; PSNR on linear values clipped '
              'to [0,1] and on their sRGB encoding (primary); foreground-pixel-weighted over views. HDR RMSE uses unclipped linear RGB. '
              'Pixels: rasterized mesh AND alpha>=%g (first training preset and compared image).' % threshold,
        training_presets={}, heldout_presets={}, albedo=None, png_folder=str(png_dir),
        png_layout='left: prediction, right: ground truth; sRGB-encoded; invalid pixels black')
    for role, views in sets:
        for preset in views.presets:
            if role == 'heldout' and preset == first: continue
            per_view, unaligned, per_channel = {}, {}, {}
            for i in range(views.camera_count):
                k = views.index[views.name(preset, i)]
                valid = covered[i] & (views.alpha[k] >= threshold)
                if principled and role == 'training':
                    relit = learned.view_radiance(views, k, albedo[i], None if material_raw is None else material_raw[i]
                                                  ).astype(np.float32)  # learned material + lighting
                    if gt_bound and (channels or learned.environment is not None):
                        # Ceiling of the model on this training preset too (GT material/albedo + TRUE lighting).
                        folder = views.folders[views.presets.index(preset)]
                        bound.setdefault(preset, {})['test_%03d' % i] = _image_metrics(
                            heldout_render(folder, i, None), views.rgb[k], valid)
                elif principled:
                    # Learned material (scalar-aligned) under the held-out preset's TRUE lighting.
                    folder = views.folders[views.presets.index(preset)]
                    relit = heldout_render(folder, i, scale[0])
                    unaligned['test_%03d' % i] = _image_metrics(heldout_render(folder, i, 1.), views.rgb[k], valid)
                    if scale_rgb is not None:
                        per_channel['test_%03d' % i] = _image_metrics(heldout_render(folder, i, scale_rgb), views.rgb[k], valid)
                    if gt_bound:
                        bound.setdefault(preset, {})['test_%03d' % i] = _image_metrics(
                            heldout_render(folder, i, None), views.rgb[k], valid)
                elif learned is not None and role == 'training':
                    relit = albedo[i]*learned_shading(views, k)  # learned lighting, no alignment needed
                elif learned is not None:
                    relit = (albedo[i]*scale).astype(np.float32)*views.shading[k]
                    unaligned['test_%03d' % i] = _image_metrics(albedo[i]*views.shading[k], views.rgb[k], valid)
                else:
                    relit = albedo[i]*views.shading[k]
                per_view['test_%03d' % i] = _image_metrics(relit, views.rgb[k], valid)
                if i < png_views: save_png('%s_%s_test_%03d.png' % (role, preset, i), relit, views.rgb[k], valid)
            row = dict(_aggregate(per_view), folder=str(views.folders[views.presets.index(preset)].resolve()), per_view=per_view)
            if learned is not None:
                row['lighting'] = ('learned (this preset was a training preset)' if role == 'training'
                                   else 'ground-truth shading x scale-aligned albedo')
                if principled:
                    row['lighting'] = ('learned material + learned lighting (training preset)' if role == 'training' else
                                       'learned material (scalar-aligned base colour/specular) under the TRUE preset lighting')
                if unaligned: row['unaligned'] = _aggregate(unaligned)
                if per_channel: row['aligned_per_channel'] = dict(_aggregate(per_channel), channel_scale=scale_rgb.tolist(),
                    scope='base colour * per-channel c (least squares vs GT albedo, as the lambert path), specular * mean(c)')
                if preset in bound:
                    row['model_upper_bound'] = dict(_aggregate(bound[preset]), scope='GT albedo + GT material.json + TRUE '
                        'lighting through the same principled shading model: the PSNR ceiling of the model approximations')
                    if channels or learned.environment is not None:
                        row['model_upper_bound']['scope'] = ('GT albedo + GT material (per-pixel AOVs where present, else '
                            'material.json) + TRUE lighting (GT envmap through the same GGX prefilter where present) through the '
                            'same principled shading model: the PSNR ceiling of the model approximations')
            report[role+'_presets'][preset] = row
    if truth is not None:
        per_view, unaligned = {}, {}
        for i in range(lit_eval.camera_count):
            valid = covered[i] & (truth_alpha[i] >= threshold)
            shown = (albedo[i]*scale).astype(np.float32)
            per_view['test_%03d' % i] = _image_metrics(shown, truth[i], valid)
            if learned is not None: unaligned['test_%03d' % i] = _image_metrics(albedo[i], truth[i], valid)
            if i < png_views: save_png('albedo_test_%03d.png' % i, shown, truth[i], valid)
        report['albedo'] = dict(_aggregate(per_view), folder=str(Path(albedo_folder).resolve()), per_view=per_view)
        if learned is not None:
            report['albedo'].update(unaligned=_aggregate(unaligned), channel_scale=scale.tolist(),
                scope='per-channel least-squares scale c applied to the predicted albedo (albedo*c, lighting/c is the same image)')
    if learned is not None:
        # Learned vs ground-truth lighting, in the albedo-aligned gauge (lighting / c).
        estimate = {}
        for p, preset in enumerate(lit_eval.presets):
            count = lit_eval.light_counts[p]
            mine = coefficients[p, :9+count]/scale[None]
            gt = np.asarray(lit_eval.gt_coefficients[p], np.float64)
            rel = lambda a, b: float(np.linalg.norm(a-b)/max(np.linalg.norm(b), 1e-20))
            per_view = {}
            for i in range(lit_eval.camera_count):
                k = lit_eval.index[lit_eval.name(preset, i)]
                valid = covered[i] & (lit_eval.alpha[k] >= threshold)
                per_view['test_%03d' % i] = _image_metrics((learned_shading(lit_eval, k)/scale).astype(np.float32), lit_eval.shading[k], valid)
            estimate[preset] = dict(terms=lit_eval.basis_terms[p], learned_aligned=mine.tolist(), ground_truth=gt.tolist(),
                sky_relative_l2=rel(mine[:9], gt[:9]), sky_dc_ratio=(mine[0]/np.maximum(gt[0], 1e-20)).tolist(),
                lights_relative_l2=[rel(mine[9+j], gt[9+j]) for j in range(count)],
                light_ratio=[(mine[9+j]/np.maximum(gt[9+j], 1e-20)).tolist() for j in range(count)],
                shading_map_psnr=_aggregate(per_view))
        if learned.geometry:
            for preset, rows in light_geometry_errors(learned, lit_eval.folders).items():
                estimate[preset]['light_geometry'] = rows
        if principled and report['material'] is not None:
            # Second gauge estimate from the training lights: learned / true light intensities (directional and point
            # rows, all channels, least squares). Highlights scale with F0*E, so specular*c_lights is the specular
            # in the true lighting gauge when the sun/lamp intensities (rather than the albedo) fix the scale.
            mine_l = np.concatenate([coefficients[p, 9:9+lit_eval.light_counts[p]] for p in range(len(lit_eval.presets))])
            true_l = np.concatenate([np.asarray(lit_eval.gt_coefficients[p], np.float64)[9:] for p in range(len(lit_eval.presets))])
            if true_l.size:
                c_lights = float((mine_l*true_l).sum()/max((true_l*true_l).sum(), 1e-20))
                report['material'].update(light_gauge=c_lights, specular_times_light_gauge=report['material']['learned']['specular']*c_lights)
        if learned.environment is not None:
            report['environment_estimate'] = environment_report(learned, lit_eval.folders, scale, png_dir, eval_resolution)
        if channels:
            report['material_pixels'] = material_pixel_report(learned, material_raw, covered, lit_eval, threshold)
            np.save(png_dir/'material_raw_pred_test.npy', material_raw.astype(np.float16))
        report['lighting_estimate'] = dict(presets=estimate, channel_scale=scale.tolist(),
            scope='Learned coefficients divided by the albedo alignment scale c vs ground truth; shading_map_psnr compares '
                  'learned S/c with the ground-truth S on test views (linear values clipped to [0,1] and sRGB).')
        if learned.geometry:
            report['lighting_estimate']['shadow_refresh'] = dict(count=learned.refreshes, seconds=learned.refresh_seconds,
                scope='Shadow re-traces (train every --visibility-refresh updates, plus test before evaluation); host wall')
    np.save(png_dir/'albedo_pred_test.npy', albedo.astype(np.float16))
    return report


def plan(args):
    from hktex_splatting.utils.experiment_io import HELDOUT_VIEWS
    backends = ('native', 'hybrid') if args.backend == 'both' else (args.backend,)
    output = args.output.resolve()
    initial = args.initial_state.resolve() if args.initial_state else output/(backends[0]+'_verify')/'initial.pt'
    common = ['--config', str(args.config.resolve()), '--support-cap', str(args.support_cap),
        '--max-contributions', str(args.max_contributions), '--max-buffer-mib', str(args.max_buffer_mib),
        '--verify-samples', str(args.verify_samples), '--evaluation-seed', str(args.evaluation_seed)]
    if args.config_overlay:
        common += ['--config-overlay', str(args.config_overlay.resolve())]
    if args.cameras_file:
        common += ['--cameras-file', str(args.cameras_file.resolve())]
    if args.image_dataset:
        common += ['--image-dataset', str(args.image_dataset.resolve())]
    if args.lit_datasets:
        common += ['--lit-datasets', *(str(p.resolve()) for p in args.lit_datasets)]
    if args.relight_eval:
        common += ['--relight-eval', *(str(p.resolve()) for p in args.relight_eval)]
    if args.albedo_eval:
        common += ['--albedo-eval', str(args.albedo_eval.resolve())]
    if args.learn_lighting == 'on':
        common += ['--learn-lighting', 'on', '--lighting-lr', repr(args.lighting_lr),
                   '--lighting-sky-l2', repr(args.lighting_sky_l2), '--lighting-warmup', str(args.lighting_warmup),
                   '--albedo-l1', repr(args.albedo_l1)]
        if args.learn_light_geometry == 'on':
            common += ['--learn-light-geometry', 'on', '--light-init', args.light_init, '--light-init-deg', repr(args.light_init_deg),
                       '--light-init-offset', repr(args.light_init_offset), '--light-init-seed', str(args.light_init_seed),
                       '--light-geometry-lr', repr(args.light_geometry_lr), '--visibility-refresh', str(args.visibility_refresh),
                       '--prt-transfer', str(args.prt_transfer.resolve())]
        if args.material == 'principled':
            common += ['--material', 'principled', '--learn-material', args.learn_material, '--learn-metallic', args.learn_metallic,
                       '--material-init-roughness', repr(args.material_init_roughness),
                       '--material-init-metallic', repr(args.material_init_metallic),
                       '--material-init-specular', repr(args.material_init_specular),
                       '--material-diffuse', args.material_diffuse, '--material-lr', repr(args.material_lr),
                       '--prt-transfer', str(args.prt_transfer.resolve())]
            if args.material_inject:
                common += ['--material-inject', str(args.material_inject.resolve())]
            if args.shading_spp != 1: common += ['--shading-spp', str(args.shading_spp)]
            if args.interreflect == 'on': common += ['--interreflect', 'on']
            if args.env_map:
                common += ['--env-map', args.env_map, '--env-map-smooth', repr(args.env_map_smooth), '--env-map-l2', repr(args.env_map_l2),
                           '--env-map-threshold', repr(args.env_map_threshold), '--env-map-eval-resolution', str(args.env_map_eval_resolution)]
                if args.env_map_lr is not None: common += ['--env-map-lr', repr(args.env_map_lr)]
    if args.view_dependence != 'off':
        common += ['--view-dependence', args.view_dependence]
    if args.material_channels:
        # Only material-channel runs carry these, so default command lines are unchanged.
        common += ['--material-channels', args.material_channels]
        if '--material-init-roughness' not in common:
            common += ['--material-init-roughness', repr(args.material_init_roughness),
                       '--material-init-metallic', repr(args.material_init_metallic),
                       '--material-init-specular', repr(args.material_init_specular)]
    for flag in ('iterations', 'kernels', 'seed'):
        if getattr(args, flag) is not None: common += ['--'+flag, str(getattr(args, flag))]
    common += ['--kernel-budget', args.kernel_budget]
    common += ['--supervision', args.supervision, '--resolution', str(args.resolution),
               '--visibility',args.visibility,'--visibility-cache-mib',str(args.visibility_cache_mib),
               '--target-sampling', args.target_sampling, '--max-target-texture-mib', str(args.max_target_texture_mib),
               '--raster-backend',args.raster_backend,'--raster-near',str(args.raster_near),
               '--hks-raster-io', args.hks_raster_io, '--corner-evaluation', args.corner_evaluation]
    common += ['--support-domain', args.support_domain,
               '--footprint-tau', str(args.footprint_tau), '--footprint-rgb-tol', str(args.footprint_rgb_tol),
               '--footprint-weight-floor', str(args.footprint_weight_floor),
               '--footprint-rank-prune', args.footprint_rank_prune]
    common += ['--lighting', args.lighting, '--light-direction', *map(str, args.light_direction),
               '--lighting-backend', args.lighting_backend,
               '--light-ambient', str(args.light_ambient), '--light-intensity', str(args.light_intensity),
               '--material-roughness', str(args.material_roughness), '--material-specular', str(args.material_specular)]
    if args.allow_native_approximation:common.append('--allow-native-approximation')
    common += ['--max-initial-psnr-drop-db',str(args.max_initial_psnr_drop_db)]
    if args.trace_diagnostics: common.append('--trace-diagnostics')
    if args.shared_initial_model: common.append('--shared-initial-model')
    if args.no_training_plots: common.append('--no-training-plots')
    common += ['--surface-adapter', args.surface_adapter, '--profile-start', str(args.profile_start),
               '--profile-steps', str(args.profile_steps)]
    jobs = []
    for verification in (True, False):
        if args.verify_only and not verification: break
        for index, backend in enumerate(backends):
            name = backend+('_verify' if verification else '_train')
            command = [sys.executable, '-B', '-m', 'splatting_script.experiments.train_surface', '--worker', '--execute',
                       '--backend', backend, '--run-dir', str(output/name), *common]
            if verification: command.append('--verify-only')
            elif not args.no_gate_reuse:
                # The train job reruns the verify gate only when reuse is disabled.
                command += ['--reuse-gate', str(output/(backend+'_verify'))]
            if args.initial_state or not (verification and index == 0):
                command += ['--initial-state', str(initial)]
            jobs.append(dict(id=name, backend=backend, role='verification' if verification else 'training',
                             command=command, run=str(output/name)))
    workflow = dict(format='hktex_full_surface_workflow_v1', gpu_started=False, output=str(output),
        jobs=jobs, initial_snapshot=str(initial),
        config_inputs=[str(args.config.resolve())]+([str(args.config_overlay.resolve())] if args.config_overlay else []),
        initialization_policy=initialization_policy(args),
        raster_backend=args.raster_backend, raster_near=args.raster_near, **support_controls(args),
        visibility=args.visibility, visibility_cache_mib=args.visibility_cache_mib,
        target_sampling=args.target_sampling, max_target_texture_mib=args.max_target_texture_mib,
        supervision=args.supervision, resolution=args.resolution,
        cameras_file=str(args.cameras_file.resolve()) if args.cameras_file else None,
        lighting=lighting_settings(args), kernel_budget=args.kernel_budget,
        evaluation_views=(['image test split'] if args.image_dataset else ['lit test split (training presets)'] if args.lit_datasets else list(HELDOUT_VIEWS)) if args.supervision == 'camera' else [],
        image_dataset=str(args.image_dataset.resolve()) if args.image_dataset else None,
        compiled_cache_policy='per_backend_toolchain_artifacts_v1',
        training_progress=False, trajectory_logging='buffered_jsonl_v1',
        surface_adapter=args.surface_adapter, profile_steps=args.profile_steps,
        cache_surface_sampling=False, training_plots=not args.no_training_plots,
        gate_reuse=not args.no_gate_reuse,
        protocol=('Rasterized camera pixels for both; visibility policy '+args.visibility+'; real screen tiles; no importance pool. ' if args.supervision == 'camera' else 'Original UV surface samples for both; HKS work tiles are not camera pixels. ')
                 +'Inherited original optimisation loop; native density/optimizers stay original. Requested HKS policies are recorded explicitly. '
                 'Adaptive sampling and density decisions may diverge after learning diverges. '
                 'No speedup claim is inferred from these experimental full-training records.')
    if getattr(args, 'preset', None):
        workflow.update(preset=args.preset, asset=args.asset)
    if args.lit_datasets:
        workflow.update(lit_datasets=[str(p.resolve()) for p in args.lit_datasets],
            relight_eval=[str(p.resolve()) for p in args.relight_eval or ()],
            albedo_eval=str(args.albedo_eval.resolve()) if args.albedo_eval else None)
    return workflow


def optimizer_alignment(trainer):
    """Check current optimizer/face-index bindings after original density operations."""
    parameters = {id(p) for p in trainer.model.parameters()}
    learned = getattr(trainer, 'learned_lighting', None)
    if learned is not None:  # learned lighting lives outside the model and is never replaced
        parameters |= {id(p) for p in learned.parameters()}
    for optimizer in trainer.optimizers:
        for group in optimizer.param_groups:
            for index, parameter in enumerate(group['params']):
                if id(parameter) not in parameters: raise RuntimeError('Optimizer still references a replaced parameter')
                if 'face_ids' in group and group['face_ids'][index] is not trainer.model._kernel_face_ids:
                    raise RuntimeError('Geodesic optimizer face IDs are stale')
                for name, value in optimizer.state.get(parameter, {}).items():
                    if name != 'step' and hasattr(value, 'shape') and value.shape != parameter.shape:
                        raise RuntimeError('Optimizer tensor shape no longer matches parameter: '+name)
                    if hasattr(value, 'isfinite') and not bool(value.isfinite().all()):
                        raise RuntimeError('Nonfinite optimizer state: '+name)


def check_initial_controls(controls, initial):
    """Reject source/config/software drift before a worker starts its original loop."""
    if initial is None: return
    manifest = Path(initial).parent/'manifest.json'
    if not manifest.is_file(): raise FileNotFoundError('Keep the full-surface initial.pt with its manifest.json')
    reference = json.loads(manifest.read_text())
    if reference.get('format') != 'hktex_full_surface_run_v1':
        raise ValueError('Initial snapshot companion is not a full-surface manifest')
    expected, actual = dict(reference['controls']), dict(controls)
    # An explicitly supplied initialization can be reused for another update
    # budget. Both current arms still have to use the same requested budget.
    expected.pop('requested_updates', None); actual.pop('requested_updates', None)
    if expected != actual:
        raise RuntimeError('Source/config/asset/software/hardware controls differ from the shared initial snapshot')


def worker(args):
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    before = sources()
    start = time.perf_counter()
    startup_wall = {}
    phase_start = start
    def startup_phase(name):
        nonlocal phase_start
        now = time.perf_counter()
        startup_wall[name] = now-phase_start
        phase_start = now
    try:
        gpu_guard()
        cache = configure_cache('surface_'+directory.name+'_'+str(os.getpid()), compiled_namespace=args.backend)
        os.environ['MPLBACKEND'] = 'Agg'
        # Keep all trajectory records, without terminal refresh or per-step file opens.
        os.environ['TQDM_DISABLE'] = '1'
        # Compile hktex's torch.compile functions in-process. The default 8-worker
        # pool changes no generated code, but its atexit shutdown waits 300 s.
        os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '1')
        import numpy as np
        import torch
        if not torch.cuda.is_available(): raise RuntimeError('CUDA-enabled PyTorch and an NVIDIA GPU are required')
        import mitsuba as mi
        mi.set_variant('cuda_ad_rgb')
        import hktex
        from hktex.utils import load_config, seed_everything
        from hktex.trainers.base import BaseTrainer
        from hktex_splatting.training.uv_training import (
            RecordedUvTrainer, HksUvTrainer, VerificationComplete, tree_hash,
            sampler_state, cpu_tree, native_forward,
        )
        from hktex_splatting.training.surface_adapter import surface_forward
        from hktex_splatting.utils.rng import capture_rng, preserve_rng
        from hktex_splatting.utils.experiment_io import HELDOUT_VIEWS
        from omegaconf import OmegaConf
        # Match optimisation.py's precision policy, rather than the separate
        # camera benchmark's highest-precision recipe.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision('high')
        overrides = ['use_timestamp=false', 'tag=surface_training', f'exp_root_dir={cache / "loader"}']
        for argument, key in (('seed', 'seed'), ('kernels', 'trainer.model.n_sources'), ('iterations', 'optim.iters')):
            if getattr(args, argument) is not None: overrides.append(f'{key}={getattr(args, argument)}')
        from hktex_splatting.training.material_channels import parse_channels, config_overrides, view_channels
        material_channels = parse_channels(args.material_channels) + view_channels(args.view_dependence)
        if material_channels and not args.material_inject:
            # Native out_dim = 3+K via the registered subclass (hktex/ unchanged). HKS reads the same model.
            import hktex_splatting.modules.material_texture  # registers the model type
            overrides += config_overrides(material_channels, dict(roughness=args.material_init_roughness,
                metallic=args.material_init_metallic, specular=args.material_init_specular))
        config_inputs = [str(args.config.resolve())]
        if args.config_overlay: config_inputs.append(str(args.config_overlay.resolve()))
        cfg = load_config(*config_inputs, cli_args=overrides, n_gpus=1)
        from omegaconf import open_dict
        for optimizer in cfg.trainer.optimizers:
            # Same Adam update as one multi-tensor CUDA kernel instead of a per-op foreach
            # loop (host-launch bound). Applied to both backends.
            if optimizer.name == 'Adam':
                with open_dict(optimizer): optimizer.args.fused = True
        densifiers = [c for c in cfg.trainer.density_controllers
                      if c.density_controller_type == 'density_controllers.error_based_densification']
        if args.kernel_budget == 'fixed':
            for controller in densifiers:
                controller.args.max_kernels = int(cfg.trainer.model.n_sources)
        kernel_budget = dict(mode=args.kernel_budget, initial_kernels=int(cfg.trainer.model.n_sources),
                             max_kernels=[int(c.args.max_kernels) for c in densifiers])
        if cfg.data_type != 'data.uv-texture-sampler' or cfg.trainer_type != 'trainers.uv-texture' or not cfg.trainer.use_knn_implementation:
            raise ValueError('This adapter supports the original KNN UV surface-training recipe only')
        if cfg.data.num_workers != 0:
            raise ValueError('Verifiable sampler feedback/checkpoints require data.num_workers=0')
        if not cfg.trainer.eigen_albo.use_precomputed or not cfg.trainer.eigen_albo.error_if_not_precomputed:
            raise ValueError('Prepare the spectral archive first; this training command never regenerates it')
        mesh_path = Path(cfg.data.mesh_path).resolve()
        spectral = Path(str(Path(cfg.trainer.eigen_albo.mesh_path).resolve()).rsplit('.', 1)[0]+
                        '_'+cfg.trainer.eigen_albo.get('precomputed_name', 'eigen_albo')+'_'+cfg.trainer.eigen_albo.local_frames+'.pt')
        if not mesh_path.is_file() or not spectral.is_file(): raise FileNotFoundError('Mesh or precomputed spectral archive is missing')
        startup_phase('imports_cuda_config')
        if args.supervision == 'camera': cfg.data.use_importance_sampling = False
        if args.supervision=='camera' and args.target_sampling=='gpu' and cfg.data.num_workers!=0:
            raise ValueError('GPU camera supervision requires data.num_workers=0; do not fork CUDA datasets')
        seed_everything(cfg.seed)
        data = hktex.find(cfg.data_type)(cfg.data)
        data.prepare_data(); data.setup('fit')
        startup_phase('seed_and_mesh_data_setup')
        if args.supervision == 'camera':
            from hktex_splatting.training.camera_supervision import CameraSupervision
            original = data.train_dataset
            fused_raster_io = args.backend == 'hybrid' and args.hks_raster_io == 'fused'
            train_images = evaluation_images = None
            if args.image_dataset or args.lit_datasets:  # mutually exclusive (checked in main)
                from hktex_splatting.training.image_targets import ImageViews, LitViews, mesh_normalisation
                mesh_file = Path(cfg.data.mesh_path)
                mesh_file = mesh_file if mesh_file.is_absolute() else ROOT/mesh_file
                normalisation = mesh_normalisation(mesh_file)
            if args.image_dataset:
                train_images = ImageViews(args.image_dataset, 'train', args.resolution, mesh_file, normalisation=normalisation)
                evaluation_images = ImageViews(args.image_dataset, 'test', args.resolution, mesh_file, normalisation=normalisation)
            if args.lit_datasets:
                learn = args.learn_lighting == 'on'
                geometry = args.learn_light_geometry == 'on' or args.material == 'principled'
                train_images = LitViews(args.lit_datasets, 'train', args.resolution, mesh_file, normalisation=normalisation,
                                        basis=learn, learned_light_geometry=geometry)
                evaluation_images = LitViews(args.lit_datasets, 'test', args.resolution, mesh_file, normalisation=normalisation,
                                             basis=learn, learned_light_geometry=geometry)
            data.train_dataset = CameraSupervision(original, args.resolution, target_backend=args.target_sampling, image_views=train_images,
                raster_backend=args.raster_backend,raster_near=args.raster_near, lighting=lighting_settings(args), camera_path=args.cameras_file,
                visibility=args.visibility, visibility_cache_bytes=args.visibility_cache_mib*1024**2,
                max_texture_bytes=args.max_target_texture_mib*1024**2, fused_raster_io=fused_raster_io)
            data._camera_evaluation_dataset = CameraSupervision(original, args.resolution, views=HELDOUT_VIEWS, image_views=evaluation_images,
                target_backend=args.target_sampling, target_sampler=data.train_dataset.target_sampler,
                raster_backend=args.raster_backend,raster_near=args.raster_near, lighting=lighting_settings(args), camera_path=args.cameras_file,
                visibility=args.visibility, visibility_cache_bytes=args.visibility_cache_mib*1024**2,
                fused_raster_io=fused_raster_io)
        startup_phase('sampler_cache_setup')
        cls = RecordedUvTrainer if args.backend == 'native' else HksUvTrainer
        assert cls.optimise is BaseTrainer.optimise
        trainer = cls(cfg.trainer, data, renderer_cfg=cfg.renderer)
        from hktex_splatting.training.trace_guard import install as install_trace_guard
        trace_guard = install_trace_guard(trainer)   # only with a finite tracer.max_iterations
        startup_phase('trainer_model_and_spectral_setup')
        if args.supervision == 'camera':
            if (not np.array_equal(trainer.mesh.faces.detach().cpu().numpy(), original.mesh.faces) or
                    not np.allclose(trainer.mesh.verts.detach().cpu().numpy(), original.mesh.vertices, atol=1e-6, rtol=1e-5)):
                raise ValueError('Raster target/model mesh alignment mismatch')
        fixed = (trainer.mesh.verts, trainer.mesh.faces, trainer.eigalbo_interp._eigen_vec_knn,
                 trainer.eigalbo_interp._iso_embeddings)
        fixed_versions = tuple(tensor._version for tensor in fixed)
        if any(tensor.requires_grad for tensor in fixed):
            raise ValueError('Mesh geometry and spectral assets must remain fixed')
        trainer.attach_run(directory, dict(support_cap=args.support_cap,
            lighting=lighting_settings(args),
            max_contributions=args.max_contributions, max_buffer_mib=args.max_buffer_mib,
            verify_samples=args.verify_samples, verify_only=args.verify_only, evaluation_seed=args.evaluation_seed,
            shared_initial_model=args.shared_initial_model, surface_adapter=args.surface_adapter,
            **support_controls(args), supervision=args.supervision,
            reuse_gate=str(args.reuse_gate.resolve()) if args.reuse_gate else None,training_plots=not args.no_training_plots),
            expected_initial=args.initial_state)
        light_geometry = (attach_light_geometry(trainer, data, args)
                          if args.learn_light_geometry == 'on' or args.material == 'principled' else None)
        resolved = OmegaConf.to_container(cfg, resolve=True)
        write(directory/'resolved_config.json', resolved)
        controls = dict(raster_backend=args.raster_backend, raster_near=args.raster_near, **support_controls(args),
            visibility=args.visibility, visibility_cache_mib=args.visibility_cache_mib, target_sampling=args.target_sampling,
            max_target_texture_mib=args.max_target_texture_mib, supervision=args.supervision, resolution=args.resolution,
            lighting=lighting_settings(args), lighting_target=lighting_target(args),
            camera_definitions=data.train_dataset.cameras if args.supervision == 'camera' else None,
            cameras_file_sha256=sha256(args.cameras_file) if args.cameras_file else None,
            training_views=list(data.train_dataset.views) if args.supervision == 'camera' else None,
            evaluation_view='heldout_left' if args.supervision == 'camera' else None,
            evaluation_views=list(data._camera_evaluation_dataset.views) if args.supervision == 'camera' else None,
            image_dataset=(dict(data.train_dataset.image_views.describe(),
                transforms_train_sha256=sha256(args.image_dataset/'transforms_train.json'),
                transforms_test_sha256=sha256(args.image_dataset/'transforms_test.json'))
                if args.image_dataset else None),
            compiled_cache_policy='per_backend_toolchain_artifacts_v1',
            training_progress=False, trajectory_logging='buffered_jsonl_v1',
            seed=cfg.seed, requested_updates=cfg.optim.iters, data=resolved['data'],
            config_sha256=sha256(args.config),
            trainer=resolved['trainer'], renderer=resolved['renderer'], evaluation_seed=args.evaluation_seed,
            mesh_sha256=sha256(mesh_path), spectral_sha256=sha256(spectral), sources=before,
            surface_options=dict(support_cap=args.support_cap, max_contributions=args.max_contributions,
                max_buffer_mib=args.max_buffer_mib, verify_samples=args.verify_samples,
                trace_diagnostics=args.trace_diagnostics, surface_adapter=args.surface_adapter,
                profile_start=args.profile_start, profile_steps=args.profile_steps),
            cache_surface_sampling=False, training_plots=not args.no_training_plots,
            precision=dict(matmul=torch.get_float32_matmul_precision(), tf32=torch.backends.cuda.matmul.allow_tf32),
            gpu_uuid=str(torch.cuda.get_device_properties(0).uuid))
        if args.config_overlay:
            controls['config_overlay_sha256'] = sha256(args.config_overlay)
        if args.lit_datasets:
            # Only lit runs carry these keys, so existing controls hashes are unchanged.
            controls.update(lit_datasets=dict(data.train_dataset.image_views.describe(),
                    files=lit_files(args.lit_datasets, ('train', 'test'), args.resolution, basis=args.learn_lighting == 'on')),
                relight_eval=(dict(folders=[str(p.resolve()) for p in args.relight_eval],
                    files=lit_files(args.relight_eval, ('test',), args.resolution)) if args.relight_eval else None),
                albedo_eval=(dict(folder=str(args.albedo_eval.resolve()), files=albedo_files(args.albedo_eval, args.resolution))
                    if args.albedo_eval else None))
        controls['tracer_policy'] = dict(type=cfg.trainer.tracer_type,
            avoid_holes=getattr(trainer.tracer.cfg, 'avoid_holes', None),
            max_iterations=getattr(trainer.tracer.cfg, 'max_iterations', None))
        if trace_guard is not None:  # key only when installed, so earlier controls hashes are unchanged
            controls['tracer_policy']['failed_moves'] = 'keep previous position (trace_guard)'
        controls['kernel_budget'] = kernel_budget
        if light_geometry is not None:
            controls['light_geometry'] = dict(prt_transfer_sha256=sha256(args.prt_transfer), init_mode=light_geometry['init_mode'],
                                              initial=light_geometry['initial'], bbox_diagonal=light_geometry['bbox_diagonal'])
            if light_geometry['search'] is not None:  # diagnostics only; floats stay out of the paired controls hash
                write(directory/'light_init_search.json', light_geometry['search'])
        controls['initialization_policy'] = initialization_policy(args)
        packages = {}
        for name in ('torch', 'triton', 'numpy', 'numba', 'mitsuba', 'digeo', 'faiss-gpu-cuvs', 'omegaconf'):
            try: packages[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError: packages[name] = 'not recorded under this package name'
        if args.raster_backend=='nvdiffrast':
            distribution=importlib.metadata.distribution('nvdiffrast')
            packages['nvdiffrast']=distribution.version
            packages['nvdiffrast_source']=json.loads(distribution.read_text('direct_url.json') or 'null')
        import faiss
        packages['faiss_module'] = str(faiss.__version__)
        controls['software'] = packages
        controls['cuda'] = torch.version.cuda
        controls['torch_cpu_threads'] = torch.get_num_threads()
        check_initial_controls(controls, args.initial_state)
        if args.reuse_gate:
            # Same requirement as an initial snapshot: controls must equal the verify job's.
            check_initial_controls(controls, args.reuse_gate/'initial.pt')
        write(directory/'manifest.json', dict(format='hktex_full_surface_run_v1', backend=args.backend,
            adapter=cls.__name__, inherited_loop='hktex.trainers.base.BaseTrainer.optimise',
            controls=controls, software=packages, cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(0), command=sys.argv, initial_snapshot=str(args.initial_state or directory/'initial.pt'),
            source_scope='Current working-tree files, including pre-existing local edits; not a claim of pristine upstream HKTex',
            compiler_cache=dict(policy='per_backend_toolchain_artifacts_v1', workspace=str(cache),
                paths={name:os.environ[name] for name in ('TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR',
                    'TORCH_EXTENSIONS_DIR','NUMBA_CACHE_DIR','MPLCONFIGDIR','CUDA_CACHE_PATH','XDG_CACHE_HOME')}),
            checkpoint_resume_supported=False, sample_layout='rasterized_camera_pixels' if args.supervision == 'camera' else 'surface_sample_tiles' if args.backend == 'hybrid' else 'original_surface_batch'))
        torch.cuda.synchronize()
        startup_phase('controls_provenance_and_final_gpu_wait')
        optimise_start = time.perf_counter()
        trainer.loop_started_at = optimise_start
        verified_only = False
        diagnostic = None
        if args.trace_diagnostics:
            from splatting_script.experiments.geodesic_capture import TraceDiagnostics
            diagnostic = TraceDiagnostics(torch, trainer, directory)
        profiler = None
        if args.profile_steps:
            from hktex_splatting.training.surface_profile import SurfaceStageProfiler
            profiler = SurfaceStageProfiler(torch, trainer, args.profile_start, args.profile_steps)
        with ExitStack() as stack:
            trainer._trajectory_stream = stack.enter_context(
                (directory/'trajectory.jsonl').open('x', buffering=1024*1024))
            if diagnostic is not None: stack.enter_context(diagnostic.install())
            if profiler is not None: stack.enter_context(profiler.install())
            try:
                trainer.optimise(n_iter=cfg.optim.iters)
            except VerificationComplete:
                verified_only = True
        torch.cuda.synchronize()
        optimise_seconds = time.perf_counter()-optimise_start
        training_interval = None if verified_only else time.perf_counter()-trainer.training_start
        memory = dict(allocated_bytes=torch.cuda.max_memory_allocated(), reserved_bytes=torch.cuda.max_memory_reserved(),
            scope=('Verification worker including gates; no training' if verified_only else 'Training after initial gates, before held-out evaluation/forward latency; PyTorch allocator only'))
        optimizer_alignment(trainer)
        current_fixed = (trainer.mesh.verts, trainer.mesh.faces, trainer.eigalbo_interp._eigen_vec_knn,
                         trainer.eigalbo_interp._iso_embeddings)
        if any(old is not new for old, new in zip(fixed, current_fixed)) or fixed_versions != tuple(tensor._version for tensor in fixed):
            raise RuntimeError('A fixed mesh/spectral tensor was replaced or modified in place')
        health = {name: dict(shape=list(parameter.shape), finite=bool(torch.isfinite(parameter).all()))
                  for name, parameter in trainer.model.named_parameters()}
        if not all(row['finite'] for row in health.values()): raise RuntimeError('Nonfinite final learned parameters')
        result = dict(status=('APPROXIMATE_' if args.allow_native_approximation and args.backend=='hybrid' else '')+('VERIFIED' if verified_only else 'COMPLETE'), backend=args.backend,
            lighting=lighting_settings(args), ray_traced=False,
            initial_identity=trainer.initial_identity, completed_updates=trainer.step_index,
            approximation_accepted=getattr(trainer,'native_approximation_accepted',False),
            gpu_operator_checks_passed=getattr(trainer,'gpu_operator_checks_passed',None),
            initialization=trainer.initialization_receipt,
            original_optimise_call_seconds=optimise_seconds,
            memory=memory, final_kernel_count=trainer.model.N_sources,
            kernel_count_trajectory=[dict(step=r['step'],before=r['kernel_count_before'],after=r['kernel_count_after']) for r in trainer.records],
            density_parameter_change_steps=[r['step'] for r in trainer.records if r['kernel_count_before'] != r['kernel_count_after']],
            density_parameter_replacement_steps=[r['step'] for r in trainer.records if r['parameters_replaced']],
            optimizer_bindings_verified=True, controls_sha256=tree_hash(controls), initial_snapshot_verified=True,
            performance_claim_validated=False,
            diagnostic_unvalidated=False,
            strict_render_gate_passed=trainer.strict_render_gate_passed,
            diagnostic_render_variation_accepted=trainer.diagnostic_render_variation,
            fixed_tensor_versions_verified=True,
            final_parameter_health=health,
            tracer_policy=controls['tracer_policy'],
            trace_diagnostics=diagnostic.summary() if diagnostic is not None else None,
            **(dict(trace_guard=trace_guard.summary()) if trace_guard is not None else {}),
            stage_profile=profiler.summary() if profiler is not None else None,
            surface_optimization=getattr(trainer, 'surface_optimization', None),
            supervision=args.supervision,
            raster_backend=args.raster_backend, raster_near=args.raster_near, **support_controls(args),
            device_visibility=args.raster_backend=='nvdiffrast' and args.backend=='hybrid',
            batch_identity_scope='camera metadata only; no per-step pixel fingerprint' if args.raster_backend=='nvdiffrast' else 'sample face/bary/target tensor contents',
            raster_validation=getattr(data.train_dataset.raster,'validation',None) if args.supervision=='camera' else None,
            hks_raster_io=args.hks_raster_io if args.backend=='hybrid' and args.raster_backend=='nvdiffrast' else None,
            visibility=args.visibility if args.supervision == 'camera' else None,
            camera_geometry_builds=getattr(trainer,'camera_geometry_builds',0),
            camera_geometry_hits=getattr(trainer,'camera_geometry_hits',0),
            camera_workload=getattr(trainer,'camera_workload',None),
            occupancy_stats=getattr(trainer,'occupancy_stats',None),
            camera_selector_stats=getattr(trainer,'camera_selector_stats',None),
            target_sampling=args.target_sampling if args.supervision == 'camera' else None,
            target_texture_validation=data.train_dataset.target_sampler.validation if args.supervision == 'camera' and data.train_dataset.target_sampler is not None else None,
            target_texture_device_bytes=data.train_dataset.target_sampler.device_bytes if args.supervision == 'camera' and data.train_dataset.target_sampler is not None else 0,
            target_timing_scope='Host UV/target preparation and GPU enqueue; CUDA completion is covered by synchronized training/worker times',
            camera_data_stats=dict(frames=data.train_dataset.frames, raster_seconds=data.train_dataset.raster_seconds, target_seconds=data.train_dataset.target_seconds, raster_calls=data.train_dataset.raster_calls, visibility_hits=data.train_dataset.visibility_hits, visibility_invalidations=data.train_dataset.visibility_invalidations, visibility_bytes=data.train_dataset.visibility_bytes) if args.supervision == 'camera' else None,
            sampling_probability_cache=False,
            startup_wall_seconds=startup_wall,
            loop_before_receipt_seconds=trainer.initial_receipt_started_at-optimise_start,
            initial_receipt_and_gates_seconds=trainer.initial_receipt_seconds,
            density_policy='original', optimizer_policy='original',
            density_configuration=[],
            density_events=[event for dc in trainer.density_controllers for event in getattr(dc, 'events', [])],
            training_plots=not args.no_training_plots,
            scope=('Camera rasterization (policy '+args.visibility+'), target lookup, image-space forward/backward, adaptive density and optimization. Complete worker includes setup/evaluation/saving; first frame and initial gates precede training interval. '+lighting_scope(args) if args.supervision == 'camera' else 'Inherited original surface training lifecycle plus receipt/validation/plot overhead; no camera-render timing claim.'))
        if not verified_only:
            result['training_interval_seconds'] = training_interval
            result['loop_setup_and_initial_gates_seconds'] = trainer.training_start-optimise_start
            result['final_loss'] = trainer.records[-1]['loss']
            result['batch_sequence_sha256'] = tree_hash([row['batch_sha256'] for row in trainer.records])
            checkpoint = dict(format='hktex_full_surface_checkpoint_v1', kernel_count=trainer.model.N_sources,
                model=cpu_tree(trainer.model.state_dict()), lighting=lighting_settings(args),
                learned_lighting=trainer.learned_lighting.describe() if getattr(trainer, 'learned_lighting', None) is not None else None,
                material_color_space='linear_albedo' if args.lighting=='precomputed' else 'srgb', rendered_color_space='srgb' if args.lighting=='none' else 'linear_radiance',
                optimizers=cpu_tree([o.state_dict() for o in trainer.optimizers]),
                schedulers=cpu_tree([s.state_dict() for s in trainer.schedulers]),
                rng=capture_rng(torch, trainer.device), sampler=cpu_tree(sampler_state(data)),
                density_states=cpu_tree([dc._state for dc in trainer.density_controllers]),
                kernel_barycentric_coords=cpu_tree(getattr(trainer.model._kernel_locations, 'bary_coords', None)),
                completed_updates=trainer.step_index, resume_supported=False)
            if args.env_map:
                checkpoint['learned_lighting_state'] = cpu_tree(trainer.learned_lighting.state_dict())
            with (directory/'final.pt').open('xb') as stream: torch.save(checkpoint, stream)
            result['final_model_sha256'] = tree_hash(checkpoint['model'])
            if checkpoint['learned_lighting'] is not None: result['learned_lighting'] = checkpoint['learned_lighting']
            result['final_checkpoint_sha256'] = sha256(directory/'final.pt')
            evaluation = trainer.evaluation_batch
            quality = {}
            if light_geometry is not None:
                # Held-out batches below gather shadow bits for the final light estimate.
                trainer.learned_lighting.refresh_visibility(data._camera_evaluation_dataset.image_views)
            with preserve_rng(torch, trainer.device), torch.no_grad():
                evaluations = [('surface_samples', evaluation)]
                if args.supervision == 'camera':
                    iterator = iter(data._camera_evaluation_dataset)
                    evaluations = [(view, next(iterator)) for view in data._camera_evaluation_dataset.views]
                png_dir = directory/'heldout_views' if args.image_dataset else None
                if png_dir is not None:
                    png_dir.mkdir()
                for name in ('native_field', 'trained_backend'):
                    per_view = {}
                    for index, (view, batch) in enumerate(evaluations):
                        rgb = (native_forward(trainer, batch) if name == 'native_field' or args.backend == 'native'
                               else surface_forward(trainer, batch))
                        target = batch['colour'].to(trainer.device)
                        if png_dir is not None and name == 'trained_backend' and index < 6:
                            # Prediction | photo on the evaluated pixels (sRGB); everything else black.
                            from PIL import Image
                            panels = []
                            for values in (rgb, target):
                                canvas = torch.zeros(args.resolution*args.resolution, 3, device=trainer.device)
                                canvas[batch['_camera_pixels'].to(trainer.device).long()] = values.float().clamp(0, 1)
                                panels.append(canvas.reshape(args.resolution, args.resolution, 3).cpu().numpy())
                            Image.fromarray((np.concatenate(panels, 1)*255+.5).astype(np.uint8)).save(png_dir/('%s.png' % view))
                        mse = float((rgb-target).square().mean())
                        per_view[view] = dict(mse=mse, psnr_db=None if mse == 0 else -10*np.log10(mse),
                            pixels=len(target), values=target.numel())
                    total = sum(row['values'] for row in per_view.values())
                    mse = sum(row['mse']*row['values'] for row in per_view.values())/total
                    quality[name] = dict(mse=mse, psnr_db=None if mse == 0 else -10*np.log10(mse),
                        exact_match=mse == 0, per_view=per_view,
                        scope='Foreground-sample-weighted MSE across recorded held-out views of the same mesh; '+('sRGB texture' if args.lighting=='none' else 'linear radiance')+'; PSNR reference peak=1', reference_peak=1.)
            result['heldout_surface_quality'] = quality
            if args.lit_datasets:
                forward = native_forward if args.backend == 'native' else surface_forward
                with preserve_rng(torch, trainer.device), torch.no_grad():
                    result['relighting_evaluation'] = relighting_evaluation(trainer, forward, evaluations,
                        data._camera_evaluation_dataset.image_views, args.relight_eval, args.albedo_eval, directory)
            # Separate synchronized, unprofiled forward-only measurement. Input
            # visibility/targets are held fixed; training timing includes fresh raster.
            previous_profiler=getattr(trainer,'surface_profiler',None)
            trainer.surface_profiler=None
            renderer_profiles=[(r,r.profile) for r in getattr(trainer,'_camera_renderers',{}).values()]
            for r,_ in renderer_profiles:r.profile=False
            try:
                with preserve_rng(torch,trainer.device),torch.no_grad():
                    latency=[]
                    for repetition in range(6):
                        trainer.model.reset(trainer.eigalbo_interp)
                        torch.cuda.synchronize()
                        begin=time.perf_counter()
                        rgb=(native_forward(trainer,evaluation) if args.backend=='native'
                             else surface_forward(trainer,evaluation))
                        torch.cuda.synchronize()
                        if repetition:latency.append(time.perf_counter()-begin)
                result['forward_only_latency']=dict(median_seconds=float(np.median(latency)),
                    samples_seconds=latency,warmup_calls=1,profiled=False,
                    scope='Held-out camera/sample visibility fixed; fresh source preparation, support, coefficients, material RGB and '+args.lighting+' shading; excludes raster/target/loss/backward')
            finally:
                trainer.surface_profiler=previous_profiler
                for r,profile in renderer_profiles:r.profile=profile

        # Run every end-of-run check, write the measurements either way, then fail.
        # An invalid run keeps its numbers for inspection but is marked INVALID.
        result['sources_unchanged_during_run'] = before == sources()
        problems = []
        if controls['mesh_sha256'] != sha256(mesh_path) or controls['spectral_sha256'] != sha256(spectral):
            problems.append('Mesh or spectral asset changed during this run')
        if controls['config_sha256'] != sha256(args.config):
            problems.append('Source configuration changed during this run')
        if args.config_overlay and controls['config_overlay_sha256'] != sha256(args.config_overlay):
            problems.append('Configuration overlay changed during this run')
        if args.cameras_file and controls['cameras_file_sha256'] != sha256(args.cameras_file):
            problems.append('Camera definitions changed during this run')
        for key in ('lit_datasets', 'relight_eval'):
            if controls.get(key) and controls[key]['files'] != {f: sha256(f) for f in controls[key]['files']}:
                problems.append('Lit dataset files changed during this run')
        if controls.get('albedo_eval') and controls['albedo_eval']['files'] != {f: sha256(f) for f in controls['albedo_eval']['files']}:
            problems.append('Albedo ground truth changed during this run')
        result['assets_unchanged_during_run'] = not problems
        if not result['sources_unchanged_during_run']: problems.insert(0, 'Source files changed during this run')
        result['status'] = 'INVALID: '+'; '.join(problems) if problems else 'complete'
        result['worker_wall_seconds'] = time.perf_counter()-start
        write(directory/('invalid_result.json' if problems else 'result.json'), result)
        if problems: raise RuntimeError('; '.join(problems)+' (measurements kept in invalid_result.json)')
        print('SURFACE_TRAINING_RUN='+str(directory), flush=True)
        return 0
    except Exception:
        write(directory/'failure.json', dict(traceback=traceback.format_exc(), sources_unchanged=before == sources()))
        raise


def comparison_markdown(workflow):
    lines = ['# Original HKTex versus HKS: '+('rasterized camera training' if workflow.get('supervision') == 'camera' else 'full surface-sample training'), '', workflow['protocol'], '',
        '**Experimental adapter:** raw training/quality measurements only; no validated speedup claim. '
        'Full checkpoints and manifests are retained for verification.', '', '| Job | Status |', '|---|---|']
    if workflow.get('supervision') == 'camera':
        lines[4:4] = ['Visibility: `'+workflow.get('visibility','fresh')+'`; shared target sampling: `'+workflow.get('target_sampling','cpu')+'`. GPU target times measure host work/enqueue; synchronized whole-run times include completion.', '']
        lines[4:4] = ['Triangle rasterization backend: `'+workflow.get('raster_backend','cpu')+'`; fresh GPU mode retains visibility on device for HKS. Actual camera tiles, adaptive density and original-loop optimization. Lighting: `'+workflow.get('lighting',{}).get('mode','none')+'`; final quality aggregates recorded held-out views, while initial checks and forward latency use the saved first view.', '']
    if workflow.get('kernel_budget'):
        lines[4:4] = ['Kernel budget: `'+workflow['kernel_budget']+'` ('+('main experiment: upstream densification cap, 5x the initial kernels; '
            'kernel counts may differ between arms' if workflow['kernel_budget'] == 'author' else
            'controlled comparison: capped at the initial count, both arms keep the same kernels')+').', '']
    if workflow.get('lighting', {}).get('mode') == 'precomputed':
        lighting = workflow['lighting']
        if lighting.get('material') == 'principled':
            sky = 'environment map' if lighting.get('env_map') else 'SH sky'
            channels = ', '.join(lighting.get('material_channels', []))
            shader = 'Both arms use the same principled shader and learn a per-preset '+sky+'.'
            if channels:
                shader += ' Per-pixel '+channels+' from '+lighting['material_source']+'.'
                if 'injected' not in lighting['material_source']:
                    shader += ' Native uses the HKTex pointwise texture extended with these channels.'
        elif lighting.get('learn'):
            shader = 'Both arms fit linear albedo and lighting coefficients using the shading basis.'
        else:
            shader = 'Both arms fit linear albedo with fixed per-pixel shading.'
        lines[4:4] = ['**Precomputed radiance targets.** '+shader,
                      'Training presets: '+', '.join(workflow.get('lit_datasets', []))+'.',
                      'Held-out presets: '+', '.join(workflow.get('relight_eval', []))+'.',
                      'Albedo reference: '+str(workflow.get('albedo_eval'))+'. '
                      'Aligned scores use the reference to fit brightness. Unaligned scores use the prediction directly.'
                      if lighting.get('learn') and workflow.get('albedo_eval') else '', '']
    elif workflow.get('lighting', {}).get('mode', 'none') != 'none':
        lines[4:4] = ['**Analytic lighting, not ray tracing:** both fields reconstruct sRGB material albedo, then share Lambert/GGX shading in linear radiance, including lit targets and timed forwards. Known light, fixed face normals, roughness/F0; no shadows, indirect light or inverse-light estimation. PSNR reference peak is 1 even when radiance exceeds 1. Do not compare these timings/PSNR with unlit or Mitsuba results.', 'Light/material controls: `'+json.dumps(workflow['lighting'],sort_keys=True)+'`.', '']
    if workflow.get('initialization_policy') == 'shared-camera-initial-model':
        lines[4:4] = ['**Explicit shared camera initialization:** native initial positions/face IDs and associated residual/mean colors are copied before any update. All other model fields, RNG, evaluation and fixed assets must match. Rejected proposals are retained.', '']
    elif workflow.get('initialization_policy') == 'shared-kernel-placement':
        lines[4:4] = ['**Explicit shared placement:** all workers use the first original kernel positions/face IDs. '
            'Other model fields, RNG, sample pool and held-out batch must match exactly; placement receipts '
            'and any rejected local placement proposals are retained.', '']
    lines[4:4] = ['Surface adapter: `'+workflow.get('surface_adapter', 'reference')+'`.', '']
    lines[4:4] = ['Association: '+('global spectral pixel KNN inverted into kernel/triangle support'
        if workflow.get('support_domain')=='spectral' else 'kernel footprint (spectral radius, tau='
        +str(workflow.get('footprint_tau'))+')')+'.', '']
    if workflow.get('support_domain') == 'footprint':
        lines[4:4]=['**Kernel-driven Heat-Kernel Splatting:** each kernel splats to every visible triangle within its spectral footprint '
            '(Gaussian attenuation >= tau='+str(workflow.get('footprint_tau'))+'); no per-pixel KNN. Approximates the all-kernel HKTex field, '
            'not native KNN-50; verified against the all-kernel oracle (RGB tol '+str(workflow.get('footprint_rgb_tol'))+').','']
    elif workflow.get('support_domain') == 'spectral':
        lines[4:4]=['**Spectral-support HKS:** global per-pixel float64 KNN, triangle-union coefficients and per-pixel membership filtering; no hop truncation. GPU/eager and native-field checks remain required.','']
    if workflow.get('allow_native_approximation',False):lines[4:4]=['**Approximation experiment:** strict GPU/eager operator checks remain required. Initial target PSNR may be up to '+str(workflow.get('max_initial_psnr_drop_db'))+' dB below native. Final quality and speed are unvalidated until measured.','']
    lines[4:4] = ['Corner coefficient execution: `'+workflow.get('corner_evaluation','serial')+'`.', '']
    lines[4:4] = ['HKS fixed sampling-probability cache: `'+str(workflow.get('cache_surface_sampling',False))+
        '`; training plots: `'+str(workflow.get('training_plots',True))+'`.', '']
    if workflow.get('profile_steps'):
        lines[4:4] = ['**Stage profiling enabled: diagnostic timings include synchronization overhead.**', '']
    for job in workflow['jobs']: lines.append('| '+job['id']+' | '+job.get('status', 'not_executed')+' |')
    for job in workflow['jobs']:
        validation=Path(job['run'])/'sample_validation.json'
        if job['role']=='verification' and validation.is_file():
            gate=json.loads(validation.read_text())
            if 'native_field' in gate:
                native=gate['native_field'];replay=gate.get('native_candidate_replay',{})
                lines += ['', 'Validation diagnostics for '+job['id']+' (not performance measurements):',
                    'GPU/eager implementation checks: `'+str(gate.get('operator_checks_passed'))+
                    '`; native-field equivalence: `'+str(native.get('equivalence_passed'))+'`.',
                    'Approximation accepted: `'+str(gate.get('approximation_accepted',False))+'`; initial PSNR drop dB: `'+str(gate.get('approximation_quality',{}).get('initial_psnr_drop_db'))+'`.',
                    'Support missing native selected weight fraction: `'+str(native.get('support_coverage',{}).get('missing_native_weight_fraction'))+'`.']
                if replay:
                    lines += ['Native-candidate replay: '+json.dumps({key:replay.get(key) for key in (
                        'samples','candidate_ids_equal','native_response_max_abs','native_rgb_max_abs',
                        'native_top_ids_equal','operator_rgb_max_abs','operator_contributions','operator_passed')})+'.',
                        'Replay/native parameter VJPs all close: `'+str(all(p['passed'] for p in replay['native_parameters']))+'`.']
        failure = Path(job['run'])/'failure.json'
        if failure.is_file():
            details = json.loads(failure.read_text())
            lines += ['', 'Failure in '+job['id']+':', '```text',
                      *details['traceback'].splitlines()[-12:], '```']
    runs = {}
    for job in workflow['jobs']:
        if job['role'] != 'training' or job.get('status') != 'complete': continue
        run = json.loads((Path(job['run'])/'result.json').read_text())
        run['process_wall_seconds'] = job.get('process_wall_seconds')
        run['geodesic_warnings'] = job.get('geodesic_warnings') or geodesic_log_counts(
            Path(job['run']).parent/(job['id']+'.log'))
        runs[job['backend']] = run
    if any(run.get('tracer_policy', {}).get('avoid_holes') is False for run in runs.values()):
        lines += ['', '**Boundary-stop experiment:** `avoid_holes=false` differs from the original '
                  'default boundary policy. The table records the actual setting for each backend.', '']
    if workflow.get('evaluation_views'):
        lines += ['', 'Final PSNR uses foreground-sample-weighted MSE across '+
            ', '.join(workflow['evaluation_views'])+'. Per-view scores remain in result.json; '
            'initial gates and forward latency use the saved first view.']
    lines += ['', '| Metric | Original HKTex | HKS '+('camera pixels' if workflow.get('supervision') == 'camera' else 'sample tiles')+' |', '|---|---:|---:|']
    for label, key in (('Completed updates', 'completed_updates'), ('Final kernel count', 'final_kernel_count'),
            ('Original optimise call seconds (includes setup/verification/plots)', 'original_optimise_call_seconds'),
            ('Training interval seconds (see scope)', 'training_interval_seconds'),
            ('Forward-only median seconds (fixed input visibility)', 'forward_only_latency.median_seconds'),
            ('Complete process wall seconds', 'process_wall_seconds'),
            ('Worker body seconds (excludes interpreter entry/initial source scan)', 'worker_wall_seconds'),
            ('Last sampled-batch loss', 'final_loss'),
            ('Held-out deployed surface PSNR dB', 'heldout_surface_quality.trained_backend.psnr_db'),
            ('Held-out common native-field PSNR dB', 'heldout_surface_quality.native_field.psnr_db'),
            ('Peak allocated PyTorch bytes', 'memory.allocated_bytes'), ('Peak reserved PyTorch bytes', 'memory.reserved_bytes'),
            ('Geodesic warning calls', 'geodesic_warnings.warning_calls'),
            ('Geodesic failed-sample events', 'geodesic_warnings.failed_sample_events'),
            ('Tracer avoid_holes (false = boundary stop)', 'tracer_policy.avoid_holes')):
        values = []
        for backend in ('native', 'hybrid'):
            value = runs.get(backend, {})
            for part in key.split('.'): value = value.get(part, 'N/A') if isinstance(value, dict) else 'N/A'
            values.append('N/A' if value is None else str(value))
        if workflow.get('supervision') == 'camera': label = label.replace('surface PSNR', 'camera PSNR')
        lines.append('| '+label+' | '+' | '.join(values)+' |')
    if len(runs) == 2:
        matched = runs['native']['controls_sha256'] == runs['hybrid']['controls_sha256'] and runs['native']['initial_identity'] == runs['hybrid']['initial_identity']
        lines += ['', 'Matched controls and initial model/RNG/pool/held-out receipts: '+str(matched)+'.']
        hashes=[runs[b].get('batch_sequence_sha256') for b in ('native','hybrid')]
        label=('Identical camera metadata trajectory (not pixel content)' if workflow.get('raster_backend')=='nvdiffrast'
               else 'Identical sampled-batch trajectory')
        lines += [label+': '+(str(hashes[0]==hashes[1]) if all(hashes) else 'not recorded')+'.']
    if any(run.get('relighting_evaluation') for run in runs.values()):
        lines += ['', '| Relighting test PSNR dB (sRGB primary / linear clipped) | Original HKTex | HKS |', '|---|---:|---:|']
        rows = []
        for run in runs.values():
            report = run.get('relighting_evaluation') or {}
            for role in ('training_presets', 'heldout_presets'):
                for preset in report.get(role, {}):
                    if (role, preset) not in rows: rows.append((role, preset))
            if report.get('albedo') and ('albedo', None) not in rows: rows.append(('albedo', None))
        for role, preset in rows:
            values = []
            for backend in ('native', 'hybrid'):
                report = runs.get(backend, {}).get('relighting_evaluation') or {}
                row = report.get('albedo') if role == 'albedo' else report.get(role, {}).get(preset)
                values.append('N/A' if not row else '%s / %s' % (
                    'N/A' if row['srgb_psnr_db'] is None else '%.2f' % row['srgb_psnr_db'],
                    'N/A' if row['linear_psnr_db'] is None else '%.2f' % row['linear_psnr_db']))
            label = 'Albedo vs ground truth' if role == 'albedo' else ('Training preset ' if role == 'training_presets' else 'Held-out preset ')+preset
            lines.append('| '+label+' | '+' | '.join(values)+' |')
        materials = {b: (runs.get(b, {}).get('relighting_evaluation') or {}).get('material') for b in ('native', 'hybrid')}
        if any(materials.values()):
            truth = next((m['ground_truth'] for m in materials.values() if m and m.get('ground_truth')), None) or {}
            lines += ['', 'Principled material (held-out rows render the learned material under the TRUE preset lighting, '
                      'base colour/specular multiplied by the scalar gauge c fitted on the base colour vs GT albedo; unaligned in result.json).', '',
                      '| Learned material (init → learned; GT) | Original HKTex | HKS |', '|---|---:|---:|']
            for key in ('roughness', 'metallic', 'specular'):
                cells = ['N/A' if not m else '%.3f → %.3f' % (m['initial'][key], m['learned'][key]) for m in materials.values()]
                gt = truth.get(key)
                for i, backend in enumerate(materials):
                    run = runs.get(backend, {})
                    pixel = (run.get('relighting_evaluation') or {}).get('material_pixels', {}).get('channels', {}).get(key, {})
                    if gt is None: gt = pixel.get('gt_mean')
                    if pixel.get('per_pixel'):
                        source = run.get('lighting', {}).get('material_source', 'per-pixel')
                        cells[i] = '%s mean %.4f' % (source, pixel['learned_mean'])
                        if 'mae' in pixel:
                            cells[i] += ', MAE %.4f' % pixel['mae']
                lines.append('| %s (GT %s) | %s |' % (key, '%.3f' % gt if gt is not None else 'N/A', ' | '.join(cells)))
            cells = ['N/A' if not m or 'light_gauge' not in m else '%.3f (c_lights = %.3f)' % (m['specular_times_light_gauge'], m['light_gauge'])
                     for m in materials.values()]
            lines.append('| specular * c_lights, gauge from learned/true light intensities (GT %s) | %s |' % (
                '%.3f' % truth['specular'] if 'specular' in truth else 'N/A', ' | '.join(cells)))
            cells = ['N/A' if not m else '%.3f (c = %.3f)' % (m['aligned_specular'], m['alignment_scale']) for m in materials.values()]
            lines.append('| specular * c (GT %s) | %s |' % ('%.3f' % truth['specular'] if 'specular' in truth else 'N/A', ' | '.join(cells)))
            for preset in dict.fromkeys(p for b in ('native', 'hybrid')
                                        for p in ((runs.get(b, {}).get('relighting_evaluation') or {}).get('heldout_presets') or {})):
                cells = []
                for b in ('native', 'hybrid'):
                    row = ((runs.get(b, {}).get('relighting_evaluation') or {}).get('heldout_presets') or {}).get(preset) or {}
                    cells.append('%s / %s / %s' % tuple('N/A' if not row.get(key) or row[key]['srgb_psnr_db'] is None
                                                   else '%.2f' % row[key]['srgb_psnr_db'] for key in ('aligned_per_channel', 'unaligned', 'model_upper_bound')))
                lines.append('| Held-out %s sRGB PSNR per-channel-aligned / unaligned / GT-material model ceiling | %s |' % (preset, ' | '.join(cells)))
                cells = []
                for b in materials:
                    row = (runs.get(b, {}).get('relighting_evaluation') or {}).get('heldout_presets', {}).get(preset, {})
                    rmse = row.get('unaligned', {}).get('hdr_rmse')
                    cells.append('N/A' if rmse is None else '%.5g' % rmse)
                lines.append('| Held-out %s unaligned linear HDR RMSE | %s |' % (preset, ' | '.join(cells)))
        estimates = {b: (runs.get(b, {}).get('relighting_evaluation') or {}).get('lighting_estimate') for b in ('native', 'hybrid')}
        if any(estimates.values()):
            lines += ['', 'Learned lighting: albedo and held-out rows use scale-aligned albedo (scalar for principled, per-channel for Lambert) (unaligned in result.json); '
                      'training rows use the learned lighting itself.', '',
                      '| Learned lighting vs truth (aligned) | Original HKTex | HKS |', '|---|---:|---:|']
            presets = [p for e in estimates.values() if e for p in e['presets']]
            for preset in dict.fromkeys(presets):
                for label, fn in (('sky SH relative error', lambda r: '%.3f' % r['sky_relative_l2']),
                                  ('light intensity relative error', lambda r: ', '.join('%.3f' % x for x in r['lights_relative_l2']) or 'no lights'),
                                  ('lighting-map PSNR dB (sRGB)', lambda r: '%.2f' % r['shading_map_psnr']['srgb_psnr_db'])):
                    cells = [fn(e['presets'][preset]) if e and preset in e['presets'] else 'N/A' for e in estimates.values()]
                    lines.append('| '+preset+' '+label+' | '+' | '.join(cells)+' |')
                count = max((len(e['presets'][preset].get('light_geometry', [])) for e in estimates.values()
                             if e and preset in e['presets']), default=0)
                for j in range(count):
                    def geometry_cell(e):
                        rows = e['presets'][preset].get('light_geometry', []) if e and preset in e['presets'] else []
                        if j >= len(rows): return 'N/A'
                        r = rows[j]
                        return ('%.1f° → %.1f°' % (r['initial_error_deg'], r['error_deg']) if r['type'] == 'directional' else
                                '%.3f → %.3f' % (r['initial_error_relative_to_bbox_diagonal'], r['error_relative_to_bbox_diagonal']))
                    kind = next(e['presets'][preset]['light_geometry'][j]['type'] for e in estimates.values()
                                if e and preset in e['presets'] and j < len(e['presets'][preset].get('light_geometry', [])))
                    label = ('light %d direction error, start → learned' % j if kind == 'directional' else
                             'light %d position error / bbox diagonal, start → learned' % j)
                    lines.append('| '+preset+' '+label+' | '+' | '.join(geometry_cell(e) for e in estimates.values())+' |')
    for backend, run in runs.items():
        lines += ['', '## '+backend, '', 'Held-out '+('camera' if workflow.get('supervision') == 'camera' else 'surface')+' quality: `'+json.dumps(run.get('heldout_surface_quality'))+'`.',
            'Peak PyTorch allocator bytes (excludes some driver/library memory): `'+json.dumps(run['memory'])+'`.',
            'Density count-change steps (zero-based): `'+str(run['density_parameter_change_steps'])+'`.']
        if run.get('target_texture_validation'):
            lines += ['', 'Target lookup validation: `'+json.dumps(run['target_texture_validation'])+'`; fixed target GPU bytes: `'+str(run.get('target_texture_device_bytes',0))+'`.']
        if run.get('camera_data_stats'):
            lines += ['', 'Camera dataset raster/target preparation totals (host wall, including first training frame): `'+json.dumps(run['camera_data_stats'])+'`.']
            lines += ['HKS prepared geometry builds/hits: `'+str(run.get('camera_geometry_builds',0))+' / '+str(run.get('camera_geometry_hits',0))+'`.']
            lines += ['Most recent HKS frame workload/selector: `'+json.dumps(run.get('camera_workload'))+'` / `'+json.dumps(run.get('camera_selector_stats'))+'`.']
            lines += ['Kernel-count trajectory: `'+json.dumps(run.get('kernel_count_trajectory',[]))+'`.']
            if run.get('occupancy_stats'):
                lines += ['Mixed evaluator occupancy: `'+json.dumps(run['occupancy_stats'])+'`.']
        if run.get('startup_wall_seconds'):
            lines += ['', 'Startup wall scopes (include CPU work and any waits, not GPU kernel durations):', '',
                      '| Startup scope | Seconds |', '|---|---:|']
            for name, seconds in run['startup_wall_seconds'].items():
                lines.append('| '+name+' | '+str(seconds)+' |')
            lines += ['| Original-loop setup before initial receipt | '+str(run.get('loop_before_receipt_seconds'))+' |',
                      '| Initial receipt and RGB/VJP gates | '+str(run.get('initial_receipt_and_gates_seconds'))+' |']
        if run.get('stage_profile'):
            profile = run['stage_profile']
            lines += ['', profile['scope'], '', '| Stage | Calls | Inclusive wall seconds |', '|---|---:|---:|']
            for name, row in profile['stages'].items():
                lines.append('| '+name+' | '+str(row['calls'])+' | '+str(row['wall_seconds'])+' |')
            lines += ['', 'Sample/triangle reuse: `'+json.dumps(profile['sample_reuse'])+'`.']
    lines += ['', 'The original loop is inherited. Original optimization policies are required; retired custom HKS policies are not supported. Adaptive importance errors, sampled batches, '
        'kernel counts and density decisions can diverge between methods. Training interval starts after initial '
        'receipts/gates and the first batch fetch; includes subsequent sampling, logging and original plots when enabled. '
        'No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.', '']
    lines += ['Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. '
        'The original fallback retains failed positions while other updates continue. COMPLETE and finite final '
        'parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not '
        'performance evidence.', '']
    if 'sources_unchanged' in workflow:
        lines += ['Sources unchanged during workflow: '+str(workflow['sources_unchanged'])+'.', '']
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preset', choices=tuple(_PRESETS),
        help='compare-128 expands the lit spectral-support comparison recipe; splat-128 is the same recipe '
             'with footprint support; explicit options override it')
    assets = sorted(p.stem.removesuffix('_training') for p in
                    (ROOT/'splatting_script/configs').glob('*_training.yaml'))
    parser.add_argument('--asset', choices=assets,
        help='Mesh/config/camera shortcut with --preset; defaults to converse for the preset')
    parser.add_argument('--backend', choices=('both', 'native', 'hybrid'), default='both')
    parser.add_argument('--config', type=Path, default=ROOT/'splatting_script/configs/converse_training.yaml')
    parser.add_argument('--config-overlay', type=Path,
        help='Optional YAML merged after --config for BOTH backends; values and file hash are recorded')
    parser.add_argument('--iterations', type=int)
    parser.add_argument('--kernels', type=int)
    parser.add_argument('--kernel-budget', choices=('author', 'fixed'), default='author',
        help='author (main experiment): the upstream densification cap, 5x the initial kernels; '
             'fixed: cap at the initial count, so both arms keep the same kernel count (controlled speed comparison)')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--evaluation-seed', type=int, default=1729)
    parser.add_argument('--initial-state', type=Path, help='A full-surface initial.pt; identity must match, no silent reset')
    parser.add_argument('--shared-initial-model', action='store_true',
        help='Explicitly share native placement; camera mode also shares its initial residual/mean colors; all other state stays strict')
    parser.add_argument('--surface-adapter', choices=('reference', 'optimized', 'aggressive', 'direct'), default='reference',
        help='Use direct for the current GPU camera/sample-tile HKS path; other adapters are retained references. Native forward is unchanged')
    parser.add_argument('--allow-native-approximation',action='store_true',help='Explicit approximate native-field comparison; same-method implementation checks stay strict')
    parser.add_argument('--max-initial-psnr-drop-db',type=float,default=.5,help='Allowed initial validation PSNR drop vs native; not a final-quality guarantee')
    parser.add_argument('--raster-backend',choices=('cpu','nvdiffrast'),default='cpu',help='Optional fresh CUDA raster; both arms use identical raster policy')
    parser.add_argument('--hks-raster-io', choices=('reference', 'fused'), default='reference',
        help='Fuse HKS CUDA projection and raster buffer decoding; native uses reference I/O')
    parser.add_argument('--raster-near',type=float,default=.01,help='Explicit GPU clipping near plane, in mesh units; CPU reference keeps its original plane')
    parser.add_argument('--support-domain', choices=('spectral','footprint'), default='footprint',
        help='Footprint: true kernel-driven splatting with a spectral radius cutoff. '
             'Spectral: exact per-pixel KNN (rasterized HKTex, pixel-driven)')
    parser.add_argument('--footprint-tau', type=float, default=1e-2,
        help='Footprint mode: omit kernel/pixel pairs whose Gaussian attenuation is below tau')
    parser.add_argument('--footprint-weight-floor', type=float, default=0.,
        help='Footprint mode: drop kernel/face pairs whose exact per-face filtered-weight bound is below this (0 = distance only)')
    parser.add_argument('--footprint-rank-prune', choices=('on','off'), default='off',
                        help='Drop footprint pairs that provably cannot reach any pixel top-30 (lossless)')
    parser.add_argument('--footprint-rgb-tol', type=float, default=1e-3,
        help='Footprint mode: max RGB difference allowed versus the all-kernel field in the verify gate')
    parser.add_argument('--corner-evaluation',choices=('serial','parallel','shared'),default='serial',help='parallel: corner/Gram contraction in one program; shared: heat once per unique (kernel, vertex), gathered per pair')
    parser.add_argument('--visibility', choices=('fresh','reuse'), default='fresh', help='Reuse fixed view raster/geometry; rerasterize changed views. Initial work stays timed')
    parser.add_argument('--visibility-cache-mib', type=int, default=64)
    parser.add_argument('--target-sampling', choices=('cpu','gpu'), default='cpu', help='Shared camera target backend; GPU uploads fixed input pixels once and validates exact lookups')
    parser.add_argument('--max-target-texture-mib', type=int, default=512)
    parser.add_argument('--image-dataset', type=Path, default=None,
                        help='NeRF-synthetic folder: train on its train-split images, evaluate on its test split')
    parser.add_argument('--lit-datasets', type=Path, nargs='+', default=None, metavar='DIR',
                        help='Relighting training presets (rgb_linear/alpha/shading .npy at --resolution, identical cameras); '
                             'each preset contributes its own train views; requires --lighting precomputed')
    parser.add_argument('--relight-eval', type=Path, nargs='+', default=None, metavar='DIR',
                        help='Held-out lit presets: test-split relit PSNR of the learned albedo times their shading')
    parser.add_argument('--albedo-eval', type=Path, default=None, metavar='DIR',
                        help='Albedo ground truth folder (albedo_R_test.npy, alpha_R_test.npy); default: sibling "albedo" '
                             'of the first --lit-datasets folder when present')
    parser.add_argument('--learn-lighting', choices=('off', 'on'), default='off',
                        help='With --lighting precomputed: estimate each training preset\'s sky SH and light intensities jointly '
                             'with the albedo (needs shading_basis files from splatting_script.relighting.shading_maps)')
    parser.add_argument('--lighting-lr', type=float, default=1e-2, help='Adam learning rate of the learned lighting')
    parser.add_argument('--lighting-sky-l2', type=float, default=0., help='Weight of the smooth-sky prior (squared order-2 SH band) in the training loss')
    parser.add_argument('--lighting-warmup', type=int, default=0, help='Updates before the learned lighting starts moving')
    parser.add_argument('--albedo-l1', type=float, default=0., help='With --learn-lighting on: weight of the L1 prior on kernel residual colours (piecewise-constant albedo)')
    parser.add_argument('--learn-light-geometry', choices=('off', 'on'), default='off',
        help='With --learn-lighting on: also learn sun directions and lamp positions; shadows are re-traced from the estimate')
    parser.add_argument('--light-init', choices=('search', 'perturbed'), default='search',
        help='search: first estimate from the training images (only light count/type given); '
             'perturbed: diagnostic start a set distance from the truth (--light-init-deg/--light-init-offset)')
    parser.add_argument('--light-init-deg', type=float, default=20.,
        help='With --light-init perturbed: start this many degrees away from each true sun direction (random axis, seeded)')
    parser.add_argument('--light-init-offset', type=float, default=.1,
        help='With --light-init perturbed: start each lamp this fraction of the bbox diagonal from the truth (random direction)')
    parser.add_argument('--light-init-seed', type=int, default=0, help='Seed of the initial light perturbation (same in both arms)')
    parser.add_argument('--light-geometry-lr', type=float, default=1e-2,
        help='Adam rate for light directions (unit vectors); lamp positions use this times the bbox diagonal')
    parser.add_argument('--visibility-refresh', type=int, default=100, help='Updates between shadow re-traces')
    parser.add_argument('--material', choices=('lambert', 'principled'), default='lambert',
        help='With --learn-lighting on: lambert (field = albedo, rendered = albedo * learned shading) or principled '
             '(field = base colour; Burley diffuse + GGX specular with global roughness/metallic/specular; '
             'light geometry learned with --learn-light-geometry on, else fixed at the truth)')
    parser.add_argument('--learn-material', choices=('off', 'on'), default='on',
        help='With --material principled: learn the global roughness/metallic/specular (off keeps the init values)')
    parser.add_argument('--learn-metallic', choices=('off', 'on'), default='on',
        help='With --learn-material on: also learn metallic (off keeps --material-init-metallic)')
    parser.add_argument('--material-channels', default='',
        help='Comma list from roughness,metallic,specular: per-kernel raw material channels appended to the field output '
             '([P, 3+K], both backends), exposed as batch["material_raw"] before shading. Initial mean = logit of '
             '--material-init-*, residuals 0. Empty (default) = RGB only, unchanged')
    parser.add_argument('--view-dependence', choices=('off', 'sh1', 'sh2'), default='off',
        help='Photo runs (--image-dataset, --lighting none): per-kernel spherical-harmonic colour of degree 1 '
             '(9 channels) or 2 (24 channels) on top of the base colour, evaluated with the camera direction '
             '(both backends). Off (default) = one colour per surface point')
    parser.add_argument('--material-init-roughness', type=float, default=.5, help='Initial principled roughness (0.02..1)')
    parser.add_argument('--material-init-metallic', type=float, default=0., help='Initial principled metallic (0..1)')
    parser.add_argument('--material-init-specular', type=float, default=.5, help='Initial principled specular (0..1; F0 = 0.08*specular)')
    parser.add_argument('--material-diffuse', choices=('burley', 'lambert'), default='burley',
        help='Principled diffuse lobe: burley (Mitsuba principled) or lambert')
    parser.add_argument('--material-lr', type=float, default=1e-2, help='Adam rate of the material logits')
    parser.add_argument('--material-inject', type=Path, default=None,
        help='Diagnostic: folder with per-pixel GT material AOVs <channel>_128_{train,test}.npy (e.g. a lit preset folder); '
             'their logits become material_raw for every batch row instead of field channels (isolates lighting learning)')
    parser.add_argument('--env-map', default=None, metavar='HxW',
        help='With --material principled: learned equirect environment map per training preset (e.g. 32x64, 64x128; '
             'log radiance, init from the SH sky); glossy sky from its GGX-prefiltered pyramid, diffuse sky from its SH projection')
    parser.add_argument('--shading-spp', type=int, default=1, metavar='S',
        help='With --material principled: shade S x S sub-pixel rays per pixel (fixed mesh/cameras, built once) and '
             'average, like the area-downsampled targets; material stays per pixel. 1 = one ray at the pixel centre')
    parser.add_argument('--interreflect', choices=('off', 'on'), default='off',
        help='With --material principled: trace each mirror ray against the mesh; blocked lobes see the hit point\'s '
             'own glossy reflection (one extra bounce) instead of the environment')
    parser.add_argument('--env-map-lr', type=float, default=None, help='Adam rate of the log environment (default --lighting-lr)')
    parser.add_argument('--env-map-smooth', type=float, default=0., help='Weight of the mean squared log-radiance neighbour difference')
    parser.add_argument('--env-map-l2', type=float, default=0., help='Weight of the mean squared log-radiance deviation from its mean')
    parser.add_argument('--env-map-threshold', type=float, default=1e-3, help='Prefilter weights below this x row max are dropped')
    parser.add_argument('--env-map-eval-resolution', type=int, default=128,
        help='Prefilter grid height for ground-truth envmaps in the relighting evaluation (width 2x)')
    parser.add_argument('--prt-transfer', type=Path, default=ROOT/'experiments/teapot_prt/transfer.npz',
        help='PRT transfer.npz of the lit-dataset mesh (raw space); its mesh is used for shadow rays')
    parser.add_argument('--supervision', choices=('surface','camera'), default='surface', help='Camera rasterizes fresh triangles each frame; disables the surface importance pool for both arms')
    parser.add_argument('--lighting', choices=('none','diffuse','ggx','precomputed'), default='none',
        help='Optional shared analytic distant light; none preserves unlit RGB. Lit targets/loss use linear radiance, not ray tracing. '
             'precomputed: the field learns linear albedo, rendered as albedo times per-pixel shading from --lit-datasets')
    parser.add_argument('--lighting-backend', choices=('auto','torch'), default='auto',
        help='Shared shader: auto uses fused CUDA float32/fixed geometry; torch retains the independent tensor reference')
    parser.add_argument('--light-direction', nargs=3, type=float, default=(.3,.8,.6), metavar=('X','Y','Z'), help='World-space surface-to-light direction')
    parser.add_argument('--light-ambient', type=float, default=.1, help='Diffuse linear fill multiplier, not indirect illumination')
    parser.add_argument('--light-intensity', type=float, default=3., help='White distant-light linear intensity')
    parser.add_argument('--material-roughness', type=float, default=.35, help='Fixed GGX perceptual roughness, .05 to 1')
    parser.add_argument('--material-specular', type=float, default=.04, help='Fixed GGX normal-incidence Fresnel F0, 0 to 1')
    parser.add_argument('--resolution', type=int, default=128)
    parser.add_argument('--cameras-file', type=Path, help='Optional mesh-specific camera JSON; shared by both methods and recorded in provenance')
    parser.add_argument('--no-training-plots', action='store_true',
        help='Disable optional histogram/loss plots for BOTH adapters; original HKTex files stay unchanged')
    parser.add_argument('--profile-start', type=int, default=0)
    parser.add_argument('--profile-steps', type=int, default=0,
        help='Bounded synchronized stage profiling for BOTH methods; zero disables it (diagnostic timings only)')
    parser.add_argument('--verify-samples', type=int, default=32)
    parser.add_argument('--support-cap', type=int, default=0,help='Optional per-face safety cap; zero keeps all support within record/byte limits')
    parser.add_argument('--max-contributions', type=int, default=16777216)
    parser.add_argument('--max-buffer-mib', type=int, default=512)
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--no-gate-reuse', action='store_true',
        help='Rerun the full initial gate in each train job instead of reusing the passed verify gate')
    parser.add_argument('--reuse-gate', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--trace-diagnostics', action='store_true',
        help='Capture bounded failed geodesic cases and per-step counts; diagnostic timings only')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT/'experiments'/('full_surface_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')))
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--run-dir', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.asset and not args.preset:
        parser.error('--asset requires --preset; use --config for a custom workflow')
    if args.preset:
        parser.set_defaults(**_preset_defaults(args.preset, args.asset or 'converse'))
        args = parser.parse_args(argv)
    if args.image_dataset and (args.supervision != 'camera' or args.raster_backend != 'nvdiffrast'
            or args.target_sampling != 'gpu' or args.lighting != 'none'
            or not (args.image_dataset/'transforms_train.json').is_file()):
        parser.error('--image-dataset needs camera supervision, nvdiffrast, GPU targets, --lighting none and transforms_train.json')
    lit_requested = (args.lighting == 'precomputed' or args.lit_datasets or args.relight_eval or args.albedo_eval
                     or args.learn_lighting == 'on')
    if lit_requested:
        if (not args.lit_datasets or args.lighting != 'precomputed' or args.image_dataset or args.supervision != 'camera'
                or args.raster_backend != 'nvdiffrast' or args.target_sampling != 'gpu' or args.resolution != 128):
            parser.error('--lighting precomputed, --lit-datasets, --relight-eval and --albedo-eval go together: they need '
                         '--lit-datasets, --lighting precomputed, camera supervision, nvdiffrast, GPU targets, --resolution 128 '
                         'and no --image-dataset')
        for folder, splits in [(f, ('train', 'test')) for f in args.lit_datasets]+[(f, ('test',)) for f in args.relight_eval or ()]:
            missing = [n for s in splits for n in ['transforms_%s.json' % s]+['%s_%d_%s.npy' % (k, args.resolution, s)
                       for k in ('rgb_linear', 'alpha', 'shading')] if not (folder/n).is_file()]
            if missing: parser.error('Lit dataset %s is missing %s' % (folder, ', '.join(missing)))
        if args.learn_lighting == 'on':
            missing = [str(f/n) for f in args.lit_datasets for n in ['shading_basis.json']+['shading_basis_%d_%s.npy' % (args.resolution, s)
                       for s in ('train', 'test')] if not (f/n).is_file()]
            if missing: parser.error('--learn-lighting on needs shading_maps basis files: '+', '.join(missing))
        if args.learn_light_geometry == 'on' and (not args.prt_transfer.is_file() or args.visibility_refresh < 1
                or not 0 <= args.light_init_deg < 180 or args.light_init_offset < 0 or args.light_geometry_lr <= 0):
            parser.error('--learn-light-geometry on needs an existing --prt-transfer, --visibility-refresh >= 1, '
                         '0 <= --light-init-deg < 180, --light-init-offset >= 0 and a positive --light-geometry-lr')
        names = [f.resolve().name for f in [*args.lit_datasets, *(args.relight_eval or ())]]
        if len(set(names)) != len(names): parser.error('Lit preset folder names must be distinct')
        if args.albedo_eval is None:
            candidate = args.lit_datasets[0].resolve().parent/'albedo'
            if (candidate/('albedo_%d_test.npy' % args.resolution)).is_file(): args.albedo_eval = candidate
        if args.albedo_eval and not all((args.albedo_eval/('%s_%d_test.npy' % (k, args.resolution))).is_file() for k in ('albedo', 'alpha')):
            parser.error('--albedo-eval needs albedo_%d_test.npy and alpha_%d_test.npy' % (args.resolution, args.resolution))
    if args.learn_light_geometry == 'on' and args.learn_lighting != 'on':
        parser.error('--learn-light-geometry on needs --learn-lighting on')
    if args.material == 'principled' and (args.learn_lighting != 'on' or not args.prt_transfer.is_file()
            or not .02 <= args.material_init_roughness <= 1 or not 0 <= args.material_init_metallic <= 1
            or not 0 <= args.material_init_specular <= 1 or args.material_lr <= 0):
        parser.error('--material principled needs --learn-lighting on, an existing --prt-transfer, init roughness 0.02..1, '
                     'metallic/specular 0..1 and a positive --material-lr')
    try:
        channels = material_channel_list(args)
        if channels and (not .02 <= args.material_init_roughness <= 1
                or not 0 <= args.material_init_metallic <= 1 or not 0 <= args.material_init_specular <= 1):
            parser.error('--material-channels needs init roughness 0.02..1 and metallic/specular 0..1')
    except ValueError as error:
        parser.error(str(error))
    if args.view_dependence != 'off' and (args.image_dataset is None or args.lighting != 'none' or channels):
        parser.error('--view-dependence needs --image-dataset, --lighting none and no --material-channels')
    if (args.material_inject or args.env_map or (channels and not args.verify_only)) and args.material != 'principled':
        parser.error('--material-channels, --material-inject and --env-map need --material principled')
    if args.material_inject and (not channels or not all((args.material_inject/('%s_%d_%s.npy' % (c, args.resolution, s))).is_file()
                                                         for c in channels for s in ('train', 'test'))):
        parser.error('--material-inject needs --material-channels and <channel>_%d_{train,test}.npy in the folder' % args.resolution)
    if args.shading_spp < 1 or args.shading_spp > 8:
        parser.error('--shading-spp must be 1..8')
    if (args.shading_spp != 1 or args.interreflect == 'on') and args.material != 'principled':
        parser.error('--shading-spp/--interreflect need --material principled')
    if args.env_map:
        try:
            height, width = env_map_size(args.env_map)
        except ValueError:
            parser.error('--env-map must be HxW, e.g. 32x64')
        if not all(math.isfinite(v) for v in (args.env_map_smooth, args.env_map_l2, args.env_map_threshold,
                                                args.env_map_lr if args.env_map_lr is not None else 0.)):
            parser.error('Environment options must be finite')
        if height < 8 or width < 8 or args.env_map_smooth < 0 or args.env_map_l2 < 0 or not 0 <= args.env_map_threshold < 1 \
                or args.env_map_eval_resolution < 8 or (args.env_map_lr is not None and args.env_map_lr <= 0):
            parser.error('--env-map needs H, W >= 8, nonnegative priors, threshold in [0,1), eval resolution >= 8, positive rate')
    if args.cameras_file and (args.supervision!='camera' or not args.cameras_file.is_file()):
        parser.error('--cameras-file requires camera supervision and an existing JSON file')
    if (not all(math.isfinite(x) for x in (*args.light_direction,args.light_ambient,args.light_intensity,args.material_roughness,args.material_specular))
            or sum(x*x for x in args.light_direction)<=0 or args.light_ambient<0 or args.light_intensity<0
            or not .05<=args.material_roughness<=1 or not 0<=args.material_specular<=1):
        parser.error('Light/material settings must be finite, direction nonzero, intensities nonnegative, roughness .05..1 and F0 0..1')
    if args.lighting!='none' and args.supervision!='camera':
        parser.error('Lighting requires camera supervision with surface normals and view directions')
    if not 0<=args.max_initial_psnr_drop_db<float('inf'):parser.error('Initial quality bound must be finite and nonnegative')
    if not 0 < args.raster_near < float('inf'):parser.error('GPU near plane must be finite and positive')
    if args.hks_raster_io == 'fused' and args.raster_backend != 'nvdiffrast':
        parser.error('Fused HKS raster I/O requires --raster-backend nvdiffrast')
    if args.raster_backend == 'nvdiffrast' and (args.supervision != 'camera' or args.target_sampling != 'gpu' or args.visibility != 'fresh' or args.surface_adapter != 'direct'):
        parser.error('nvdiffrast requires camera supervision, GPU targets, fresh visibility and direct adapter')
    if args.raster_backend=='nvdiffrast' and args.resolution%8:parser.error('CUDA raster resolution must be a multiple of 8')
    if args.visibility_cache_mib < 1: parser.error('Visibility budget must be positive')
    if args.visibility == 'reuse' and args.supervision != 'camera':
        parser.error('Visibility reuse requires camera supervision')
    if args.max_target_texture_mib < 1: parser.error('Target texture budget must be positive')
    if args.target_sampling == 'gpu' and args.supervision != 'camera':
        parser.error('GPU target sampling requires camera supervision')
    if args.resolution < 8: parser.error('Resolution must be >=8')
    if args.profile_start < 0 or args.profile_steps < 0: parser.error('Profile start/steps must be nonnegative')
    if args.execute and os.environ.get('TRITON_INTERPRET') == '1':
        parser.error('Unset TRITON_INTERPRET for real CUDA training/verification')
    if any(v is not None and v < 1 for v in (args.iterations, args.kernels, args.verify_samples, args.max_contributions, args.max_buffer_mib)) or not 0 <= args.support_cap <= 512:
        parser.error('Counts/budgets must be positive; support cap must be 0..512 (zero uses bounded chunked reduction)')
    if not args.config.is_file(): parser.error('Configuration file does not exist')
    if args.config_overlay and not args.config_overlay.is_file(): parser.error('Configuration overlay does not exist')
    if args.initial_state and not args.initial_state.is_file(): parser.error('Initial snapshot does not exist')
    if args.worker:
        if not args.execute or args.backend == 'both' or args.run_dir is None: parser.error('Invalid internal worker command')
        code = worker(args)
        # result.json is written and closed. Skip interpreter teardown, which can
        # block for minutes on compile-worker and CUDA/Mitsuba atexit handlers.
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(code)
    from splatting_script.experiments.progress import run_job, summary_lines
    workflow = plan(args)
    if not args.execute:
        print(json.dumps(workflow, indent=2)); return 0
    gpu_guard()
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=False)
    workflow['execution_requested'] = True
    workflow['gpu_started'] = None  # Unknown until a worker leaves CUDA execution evidence.
    initial_sources = sources()
    failed = False
    verification_identity = None
    for job in workflow['jobs']:
        if failed:
            job['status'] = 'skipped_after_failure'; continue
        job_start = time.perf_counter()
        with (output/(job['id']+'.log')).open('x') as log:
            # Live bar from the worker's trajectory.jsonl; the worker itself is unchanged.
            returncode = run_job(dict(job, cwd=ROOT), log)
        job['process_wall_seconds'] = time.perf_counter()-job_start
        job['geodesic_warnings'] = geodesic_log_counts(output/(job['id']+'.log'))
        job['status'] = 'complete' if returncode == 0 else 'failed'
        job['returncode'] = returncode
        if (Path(job['run'])/'manifest.json').is_file() or (Path(job['run'])/'result.json').is_file():
            workflow['gpu_started'] = True
        failed = failed or returncode != 0
        if not failed and job['role'] == 'verification':
            receipt = json.loads((Path(job['run'])/'result.json').read_text())
            identity = (receipt['controls_sha256'], receipt['initial_identity'])
            if verification_identity is not None and identity != verification_identity:
                job['status'] = 'failed_paired_initial_controls'; failed = True
            verification_identity = identity
        write(output/(job['id']+'_receipt.json'), job)
        (output/'comparison.md').write_text(comparison_markdown(workflow))
        print(job['id']+': '+job['status'], flush=True)
    workflow['sources_unchanged'] = initial_sources == sources()
    write(output/'workflow.json', workflow)
    (output/'comparison.md').write_text(comparison_markdown(workflow))
    for line in summary_lines(workflow): print(line, flush=True)
    print('SURFACE_TRAINING_REPORT='+str(output/'comparison.md'), flush=True)
    return int(failed or not workflow['sources_unchanged'])


if __name__ == '__main__':
    raise SystemExit(main())
