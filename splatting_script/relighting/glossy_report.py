"""Previews and glossy-vs-diffuse PSNR for a glossy lit dataset (render_lit --material principled).

    python -m splatting_script.relighting.glossy_report experiments/teapot_lit_glossy \
        [--diffuse experiments/teapot_lit]
Writes <glossy>/previews/<preset>.png (rows = test views; columns = glossy render, diffuse
dataset render, specular part x3, diffuse part, all sRGB over grey), previews/highlight_motion_<preset>.png
(consecutive train views, glossy | specular x3), and <glossy>/psnr_vs_diffuse.json.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def psnr(a, b, mask):
    mse = float(((a - b) ** 2)[mask].mean())
    return 10 * math.log10(1 / max(mse, 1e-20))


def tile(rgb, alpha, size=192):
    """premultiplied linear rgb [h,w,3] -> PIL over grey."""
    bg = 40 / 255
    img = srgb(rgb + (1 - alpha[..., None]) * bg ** 2.2)
    return Image.fromarray((img * 255 + 0.5).astype(np.uint8)).resize((size, size), Image.NEAREST)


def sheet(rows, labels, col_labels, size=192, path=None):
    lw, th = 110, 18
    out = Image.new('RGB', (lw + size * len(col_labels), th + size * len(rows)), (40, 40, 40))
    d = ImageDraw.Draw(out)
    for c, t in enumerate(col_labels):
        d.text((lw + c * size + 4, 3), t, fill=(230, 230, 230))
    for r, (row, lab) in enumerate(zip(rows, labels)):
        d.text((6, th + r * size + size // 2), lab, fill=(230, 230, 230))
        for c, im in enumerate(row):
            out.paste(im, (lw + c * size, th + r * size))
    out.save(path)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('glossy', type=Path)
    p.add_argument('--diffuse', type=Path, default=ROOT / 'experiments/teapot_lit')
    p.add_argument('--views', type=int, nargs='+', default=[0, 5, 10, 15])
    p.add_argument('--motion-views', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    a = p.parse_args(argv)
    g = a.glossy
    (g / 'previews').mkdir(exist_ok=True)
    presets = [q.parent.name for q in sorted(g.glob('*/preset.json'))]
    report = {}
    for name in presets:
        entry = {}
        for split in ('train', 'test'):
            L = lambda f, d=g: np.load(d / name / ('%s_128_%s.npy' % (f, split))).astype(np.float32)  # noqa: E731
            rgb, alpha, dif, spec = L('rgb_linear'), np.load(g / name / ('alpha_128_%s.npy' % split)), \
                L('diffuse_linear'), L('specular_linear')
            ref = L('rgb_linear', a.diffuse)[:len(rgb)]
            m = np.broadcast_to((np.load(a.diffuse / name / ('alpha_128_%s.npy' % split))[:len(rgb)] >= 0.99)
                                & (alpha >= 0.99), rgb.shape[:-1])
            entry[split] = dict(
                glossy_vs_diffuse_dataset=dict(psnr_linear=psnr(np.clip(rgb, 0, 1), np.clip(ref, 0, 1), m),
                                               psnr_srgb=psnr(srgb(rgb), srgb(ref), m)),
                glossy_vs_own_diffuse_part=dict(psnr_linear=psnr(np.clip(rgb, 0, 1), np.clip(dif, 0, 1), m),
                                                psnr_srgb=psnr(srgb(rgb), srgb(dif), m)),
                specular_energy_fraction=float(spec[m].sum() / max(rgb[m].sum(), 1e-20)),
                specular_p99=float(np.percentile(spec[m].max(-1), 99)),
                fg_pixels=int(m.sum()))
            if split == 'test':
                rows = []
                for v in a.views:
                    al = alpha[v].astype(np.float32)
                    rows.append([tile(rgb[v], al), tile(ref[v], al), tile(3 * np.clip(spec[v], 0, None), al),
                                 tile(dif[v], al)])
                sheet(rows, ['test %d' % v for v in a.views],
                      ['glossy', 'diffuse dataset', 'specular x3', 'diffuse part'],
                      path=g / 'previews' / ('%s.png' % name))
            else:
                rows = [[tile(rgb[v], alpha[v].astype(np.float32)), tile(3 * np.clip(spec[v], 0, None), alpha[v].astype(np.float32))]
                        for v in a.motion_views]
                sheet(rows, ['train %d' % v for v in a.motion_views], ['glossy', 'specular x3'],
                      path=g / 'previews' / ('highlight_motion_%s.png' % name))
        report[name] = entry
        print(name, json.dumps(entry))
    (g / 'psnr_vs_diffuse.json').write_text(json.dumps(dict(
        note='128x128, pixels with alpha>=0.99 in both datasets; linear PSNR on [0,1]-clipped values, '
             'sRGB PSNR after clip+sRGB OETF. glossy_vs_diffuse_dataset: vs experiments/teapot_lit (diffuse BSDF, '
             'max_depth 2). glossy_vs_own_diffuse_part: vs (1-metallic)*diffuse lobe of the same scene/max_depth.',
        presets=report), indent=1))
    print('wrote', g / 'psnr_vs_diffuse.json')


if __name__ == '__main__':
    main()
