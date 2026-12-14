"""Per-pixel shading multipliers S for lit datasets (the sh.py contract with albedo = 1).

For each preset folder experiments/teapot_lit/<preset>/ (preset.json + transforms_*.json)
writes shading_128_{split}.npy, float32 [V,128,128,3], so that a Lambertian surface with
albedo a renders as a * S. S combines the shadowed sky transfer (prt transfer.npz,
interpolated at the primary hit) and every directional / point light with binary
shadow-ray visibility, all evaluated on the reconstructed mesh.

If experiments/teapot_lit/albedo/albedo_128_test.npy exists, it also reports how well
GT albedo * S explains the preset's GT test render (an upper bound for relit quality,
limited by the reconstructed geometry and 128-pixel box filtering).

    python -m splatting_script.relighting.shading_maps experiments/teapot_lit/day [...]
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from splatting_script.relighting import prt

ROOT = Path(__file__).resolve().parents[2]


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def psnr(a, b, mask):
    mse = float(((a - b) ** 2)[mask].mean())
    return 10 * math.log10(1 / max(mse, 1e-20))


def shading(vertices, faces, transfer, preset, split, folder, res):
    """S [V,R,R,3], hit mask, and the linear basis [V,R,R,9+L] with S == basis @ coefficients.

    Basis terms: the 9 interpolated sky transfer values (coefficient: sky_sh row), then per
    light V*max(0,n.w)/pi for directional lights (coefficient: irradiance) or
    V*max(0,n.w)/(pi d^2) for point lights (coefficient: intensity)."""
    hits = prt.light_visibility(vertices, faces, preset['lights'], split, res=res,
                                dataset=folder, normals=transfer['normals'])
    T = prt.interpolate(transfer['T'], faces, hits['face_id'], hits['bary'])
    normals, positions = hits['normal'].astype(np.float64), hits['position'].astype(np.float64)
    ones = np.ones(normals.shape, np.float64)
    S = prt.shade(ones, T, normals, positions, preset['sky_sh'], preset['lights'],
                  hits['visibility'].astype(np.float64))
    terms = [T]
    for li, (w, d) in enumerate(prt.light_directions(preset['lights'], positions)):
        cos = np.maximum((normals * w).sum(-1), 0)
        falloff = 1.0 if np.isinf(d).all() else 1.0 / np.maximum(d, 1e-20) ** 2
        terms.append((hits['visibility'][li] * cos * falloff / math.pi)[..., None])
    basis = np.concatenate(terms, -1)
    hit = hits['hit']
    basis = np.where(hit[..., None], basis, 0).astype(np.float32)
    return np.where(hit[..., None], S, 0).astype(np.float32), hit, basis


def coefficients(preset):
    """[9+L, 3] coefficients matching the basis order of shading()."""
    rows = [np.asarray(preset['sky_sh'], np.float64)]
    for light in preset['lights']:
        rows.append(np.asarray(light['irradiance' if light['type'] == 'directional' else 'intensity'],
                               np.float64)[None])
    return np.concatenate(rows, 0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('presets', nargs='+', type=Path)
    p.add_argument('--transfer', type=Path, default=ROOT / 'experiments/teapot_prt/transfer.npz')
    p.add_argument('--resolution', type=int, default=128)
    p.add_argument('--splits', nargs='+', default=['train', 'test'])
    p.add_argument('--albedo-dir', type=Path, default=ROOT / 'experiments/teapot_lit/albedo')
    p.add_argument('--target-name', default='rgb_linear',
                   help='image compared with GT albedo * S (glossy datasets: diffuse_lobe)')
    p.add_argument('--report', type=Path, default=ROOT / 'experiments/teapot_prt/shading_maps_report.json')
    args = p.parse_args(argv)
    transfer = dict(np.load(args.transfer))
    vertices, faces = transfer['vertices'].astype(np.float64), transfer['faces'].astype(np.int64)
    albedo_dir = args.albedo_dir
    report = {}
    for folder in args.presets:
        folder = folder.resolve()
        preset = prt.load_preset(folder / 'preset.json')
        entry = {}
        gt = coefficients(preset)
        terms = ['sky_sh_%d' % k for k in range(9)] + ['%s_%d' % (light['type'], i)
                                                        for i, light in enumerate(preset['lights'])]
        (folder / 'shading_basis.json').write_text(json.dumps(dict(
            terms=terms, gt_coefficients=gt.tolist(), resolution=args.resolution,
            rule='shading = basis @ coefficients; basis = sky transfer (9) then per light '
                 'V*max(0,n.w)/pi (directional, coefficient irradiance) or V*max(0,n.w)/(pi d^2) '
                 '(point, coefficient intensity); raw render space'), indent=2))
        for split in args.splits:
            S, hit, basis = shading(vertices, faces, transfer, preset, split, folder, args.resolution)
            rebuilt = basis.astype(np.float64) @ gt
            error = float(np.abs(rebuilt - S).max())
            if error > 1e-4 * max(1.0, float(S.max())):
                raise RuntimeError('%s/%s: basis @ coefficients differs from S by %g' % (folder.name, split, error))
            np.save(folder / f'shading_{args.resolution}_{split}.npy', S)
            np.save(folder / f'shading_basis_{args.resolution}_{split}.npy', basis)
            entry[split] = dict(views=len(S), hit_fraction=float(hit.mean()), basis_terms=len(terms),
                                basis_reconstruction_max_abs=error,
                                shading_mean=float(S[hit].mean()), shading_max=float(S.max()))
            gt_albedo = albedo_dir / f'albedo_{args.resolution}_{split}.npy'
            target = folder / f'{args.target_name}_{args.resolution}_{split}.npy'
            alpha = folder / f'alpha_{args.resolution}_{split}.npy'
            if gt_albedo.exists() and target.exists() and alpha.exists():
                a = np.load(gt_albedo).astype(np.float32)
                t = np.load(target).astype(np.float32)
                m = (np.load(alpha) >= 0.99) & hit
                pred = a * S
                entry[split]['gt_albedo_x_S'] = dict(
                    psnr_linear=psnr(np.clip(pred, 0, 1), np.clip(t, 0, 1), m),
                    psnr_srgb=psnr(srgb(pred), srgb(t), m),
                    mean_ratio=float(pred[m].sum() / max(t[m].sum(), 1e-20)),
                    target=args.target_name,
                    scope='upper bound: GT albedo, reconstructed geometry, contract shading')
        report[folder.name] = entry
        print(folder.name, json.dumps(entry))
    out = args.report
    out.write_text(json.dumps(report, indent=2))
    print('wrote', out)


if __name__ == '__main__':
    main()
