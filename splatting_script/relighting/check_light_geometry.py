"""GPU self-test of learned light geometry (LearnedLighting.enable_geometry + shadow re-tracing).

1. Truth reproduction: started at the true light directions/positions with the true
   coefficients, the rebuilt light columns and the learned shading S must equal the stored
   shading basis / shading maps of every training view (same PRT rays, float32 rounding).
2. Recovery: started --deg degrees / --offset bbox diagonals away from the truth, fitting only
   the light geometry to the true shading maps (albedo-free, coefficients fixed at the truth)
   must bring every light back, with shadows re-traced every --refresh steps.
3. Search: the truth-free first estimate from the training images (train_surface
   --light-init search) and the same geometry-only fit started from it.

    python -B -m splatting_script.relighting.check_light_geometry \
        experiments/teapot_lit/day experiments/teapot_lit/sunset experiments/teapot_lit/night
"""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from hktex_splatting.training.image_targets import LitViews, mesh_normalisation
from hktex_splatting.training.learned_lighting import LearnedLighting
from splatting_script.experiments.train_surface import attach_light_geometry, light_geometry_errors

ROOT = Path(__file__).resolve().parents[2]


def setup(folders, args, deg, offset, mode='perturbed'):
    normalisation = mesh_normalisation(args.mesh)
    views = {split: LitViews(folders, split, 128, args.mesh, normalisation=normalisation, basis=True,
                             learned_light_geometry=True) for split in ('train', 'test')}
    learned = LearnedLighting(views['train'].presets, views['train'].light_counts).cuda()
    # True coefficients, so S depends on the light geometry only.
    with torch.no_grad():
        for p, gt in enumerate(views['train'].gt_coefficients):
            gt = torch.as_tensor(gt, dtype=torch.float32, device='cuda')
            learned.sky[p] = gt[:9]
            learned.log_lights[p, :len(gt) - 9] = gt[9:].clamp_min(1e-12).log()
    trainer = SimpleNamespace(learned_lighting=learned, _lighting_optimizer=torch.optim.Adam(
        [dict(params=[learned.sky], base_lr=0.), dict(params=[learned.log_lights], base_lr=0.)], lr=0.))
    data = SimpleNamespace(train_dataset=SimpleNamespace(image_views=views['train']),
                           _camera_evaluation_dataset=SimpleNamespace(image_views=views['test']))
    attached = attach_light_geometry(trainer, data, SimpleNamespace(prt_transfer=args.transfer, light_init_seed=args.seed,
        light_init=mode, light_init_deg=deg, light_init_offset=offset, light_geometry_lr=args.lr))
    return views, learned, attached


def recover(views, learned, args):
    optimizer = torch.optim.Adam([dict(params=[learned.light_direction], lr=args.lr),
                                  dict(params=[learned.light_position], lr=args.lr * learned.geometry_scale)])
    train = views['train']
    gen = np.random.default_rng(args.seed)
    history = []
    for step in range(args.steps + 1):
        if step % args.refresh == 0:
            learned.refresh_visibility(train)
            errors = light_geometry_errors(learned, train.folders)
            history.append(dict(step=step, errors={preset: [r.get('error_deg', r.get('error_relative_to_bbox_diagonal'))
                                                            for r in rows_] for preset, rows_ in errors.items()}))
            print(history[-1], flush=True)
        if step == args.steps:
            break
        ks = gen.choice(len(train.names), 16, replace=False)
        basis, pre, surface, target = rows(train, learned, ks)
        hit = basis[:, 0] != 0
        loss = (learned(basis[hit], pre[hit], tuple(s[hit] for s in surface)) - target[hit]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        if step == 0 and not all(torch.isfinite(t.grad).all() for t in (learned.light_direction, learned.light_position)):
            raise SystemExit('Nonfinite light geometry gradient')
        optimizer.step()
    return dict(steps=args.steps, refresh=args.refresh, lr=args.lr, final=light_geometry_errors(learned, train.folders),
                history=history, refreshes=learned.refreshes, refresh_seconds=learned.refresh_seconds)


def rows(views, learned, ks):
    g, L = views.light_geometry, learned.width - 9
    cams = torch.as_tensor(views.camera_index[ks], device='cuda')
    pos = g['position'][cams].reshape(-1, 3); nor = g['normal'][cams].reshape(-1, 3)
    vis = views.light_visibility[torch.as_tensor(ks, device='cuda')].reshape(-1, L)
    pre = torch.as_tensor(np.repeat(views.preset_index[ks], views.resolution ** 2), device='cuda')
    basis = torch.as_tensor(views.basis[ks], device='cuda').reshape(-1, learned.width)
    target = torch.as_tensor(views.shading[ks], device='cuda').reshape(-1, 3)
    return basis, pre, (pos, nor, vis), target


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('presets', nargs='+', type=Path)
    p.add_argument('--mesh', type=Path, default=ROOT / 'data/teapot_recon/prepared/teapot_recon.glb')
    p.add_argument('--transfer', type=Path, default=ROOT / 'experiments/teapot_prt/transfer.npz')
    p.add_argument('--deg', type=float, default=20.)
    p.add_argument('--offset', type=float, default=.1)
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--refresh', type=int, default=50)
    p.add_argument('--lr', type=float, default=1e-2)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--output', type=Path, default=ROOT / 'experiments/teapot_prt/light_geometry_check.json')
    args = p.parse_args(argv)
    report = {}

    # 1. Truth reproduction.
    views, learned, _ = setup(args.presets, args, 0., 0.)
    stored = {split: LitViews(args.presets, split, 128, args.mesh, normalisation=mesh_normalisation(args.mesh),
                              basis=True) for split in ('train', 'test')}
    for split in ('train', 'test'):
        v = views[split]
        # Shadow rays are re-traced from float32 light parameters, so a few grazing rays may flip:
        # count mismatching pixels rather than trusting a single maximum.
        column_error, bad, pixels, worst = 0., 0, 0, 0.
        for k in range(len(v.names)):
            basis, pre, surface, target = rows(v, learned, [k])
            with torch.no_grad():
                columns = learned.light_columns(*surface, pre)
            reference = torch.as_tensor(stored[split].basis[k][..., 9:], device='cuda').reshape(len(columns), -1)
            difference = (columns - reference).abs()
            column_error = max(column_error, float(difference.max()))
            error = np.abs(learned.view_shading(v, k) - v.shading[k]).max(-1)
            hit = v.shading[k].max(-1) > 0
            bad += int((error[hit] > 1e-4 * max(1., float(v.shading.max()))).sum()); pixels += int(hit.sum())
            worst = max(worst, float(error.max()))
        report['truth_reproduction_' + split] = dict(mismatching_pixel_fraction=bad / max(pixels, 1), mismatching_pixels=bad,
            pixels=pixels, max_shading_error=worst, max_light_column_error=column_error,
            shading_max=float(v.shading.max()), views=len(v.names))
        print(split, report['truth_reproduction_' + split], flush=True)
    if not all(r['mismatching_pixel_fraction'] <= 1e-4 for key, r in report.items() if key.startswith('truth')):
        raise SystemExit('Learned light geometry does not reproduce the stored shading at the truth')

    # 2. Recovery from a perturbed start (geometry only).
    views, learned, _ = setup(args.presets, args, args.deg, args.offset)
    report['recovery'] = dict(start_deg=args.deg, start_offset=args.offset, **recover(views, learned, args))
    # 3. Truth-free search start, then the same geometry-only fit.
    started = time.perf_counter()
    views, learned, attached = setup(args.presets, args, 0., 0., mode='search')
    report['search'] = dict(attach_seconds=time.perf_counter() - started, log=attached['search'],
                            initial=light_geometry_errors(learned, views['train'].folders))
    print('search start', {p: [r.get('initial_error_deg', r.get('initial_error_relative_to_bbox_diagonal')) for r in rows_]
                           for p, rows_ in report['search']['initial'].items()}, flush=True)
    report['search']['recovery'] = recover(views, learned, args)
    args.output.write_text(json.dumps(report, indent=2))
    print('wrote', args.output)


if __name__ == '__main__':
    main()
