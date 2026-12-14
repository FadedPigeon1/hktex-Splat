"""Previews for a real-material (render_lit --material asset) dataset, e.g. experiments/teapot_lit_chrome.

    python -m splatting_script.relighting.chrome_report experiments/teapot_lit_chrome \
        [--diffuse experiments/teapot_lit] [--glossy experiments/teapot_lit_glossy]
Writes <out>/previews/<preset>.png (rows = test views; columns = asset render (clip), the same
tone-mapped x/(1+x) (shows the > 1 glints), glossy dataset, diffuse dataset (when that preset
exists there), GT roughness, GT base colour), previews/highlight_motion_<preset>.png (consecutive
train views), previews/overview.png (all presets, 4 test views each, 400 px) and
<out>/previews/report.json (per preset: fg mean, p99, glint energy, PSNR vs glossy/diffuse datasets).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from splatting_script.relighting.glossy_report import psnr, sheet, srgb, tile

ROOT = Path(__file__).resolve().parents[2]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('--diffuse', type=Path, default=ROOT / 'experiments/teapot_lit')
    p.add_argument('--glossy', type=Path, default=ROOT / 'experiments/teapot_lit_glossy')
    p.add_argument('--views', type=int, nargs='+', default=[0, 5, 10, 15])
    p.add_argument('--motion-views', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    a = p.parse_args(argv)
    g = a.out
    (g / 'previews').mkdir(exist_ok=True)
    presets = [q.parent.name for q in sorted(g.glob('*/preset.json'))]
    rough = np.load(g / 'material' / 'roughness_128_test.npy')
    alb = np.load(g / 'albedo' / 'albedo_128_test.npy').astype(np.float32)
    report = {}
    overview = []
    for name in presets:
        rgb = np.load(g / name / 'rgb_linear_128_test.npy').astype(np.float32)
        alpha = np.load(g / name / 'alpha_128_test.npy').astype(np.float32)
        m = np.broadcast_to((alpha >= 0.99)[..., None], rgb.shape)
        fg = rgb[alpha >= 0.99]
        entry = dict(mean_fg_rgb=fg.mean(0).tolist(), p99_fg_maxrgb=float(np.percentile(fg.max(-1), 99)),
                     max_fg=float(fg.max()), energy_fraction_in_px_above_1=float(fg[fg.max(-1) > 1].sum() / fg.sum()))
        refs = {}
        for key, d in (('glossy', a.glossy), ('diffuse', a.diffuse)):
            f = d / name / 'rgb_linear_128_test.npy'
            if f.exists():
                refs[key] = np.load(f)[:len(rgb)].astype(np.float32)
                entry['psnr_srgb_vs_%s_dataset' % key] = psnr(srgb(rgb), srgb(refs[key]), m)
        rows = []
        for v in a.views:
            al = alpha[v]
            row = [tile(rgb[v], al), tile(rgb[v] / (1 + rgb[v]), al)]
            row += [tile(refs[k][v], al) for k in ('glossy', 'diffuse') if k in refs]
            row += [tile(np.repeat(rough[v][..., None], 3, -1), al), tile(alb[v], al)]
            rows.append(row)
        cols = ['chrome', 'chrome x/(1+x)'] + ['%s dataset' % k for k in ('glossy', 'diffuse') if k in refs] + \
            ['GT roughness', 'GT base colour']
        sheet(rows, ['test %d' % v for v in a.views], cols, path=g / 'previews' / ('%s.png' % name))
        tr = np.load(g / name / 'rgb_linear_128_train.npy', mmap_mode='r')
        ta = np.load(g / name / 'alpha_128_train.npy', mmap_mode='r')
        rows = [[tile(np.asarray(tr[v], np.float32), np.asarray(ta[v], np.float32))] for v in a.motion_views]
        sheet(rows, ['train %d' % v for v in a.motion_views], ['chrome'],
              path=g / 'previews' / ('highlight_motion_%s.png' % name))
        # overview from the full-resolution PNGs (sRGB, clipped) over grey
        ims = []
        for v in a.views:
            im = Image.open(g / name / 'test' / ('r_%03d.png' % v)).convert('RGBA')
            bg = Image.new('RGBA', im.size, (40, 40, 40, 255))
            ims.append(Image.alpha_composite(bg, im).convert('RGB').resize((400, 400), Image.LANCZOS))
        overview.append((name, ims))
        report[name] = entry
        print(name, json.dumps(entry))
    from PIL import ImageDraw
    sh = Image.new('RGB', (110 + 400 * len(a.views), 400 * len(overview)), (40, 40, 40))
    d = ImageDraw.Draw(sh)
    for r, (name, ims) in enumerate(overview):
        d.text((8, r * 400 + 195), name, fill=(230, 230, 230))
        for c, im in enumerate(ims):
            sh.paste(im, (110 + c * 400, r * 400))
    sh.save(g / 'previews' / 'overview.png')
    (g / 'previews' / 'report.json').write_text(json.dumps(dict(
        note='128x128 test split, fg = alpha >= 0.99. psnr_srgb_vs_*: sRGB after clip to [0,1], vs the same preset of '
             'the glossy (constant roughness 0.3, metallic 0) / diffuse datasets (material change, not an error).',
        presets=report), indent=1))
    print('wrote', g / 'previews')


if __name__ == '__main__':
    main()
