"""Reconstruct a mesh from a NeRF-synthetic image set with 2D Gaussian Splatting.

Runs the vendored 2DGS scripts (one documented compatibility fix, see twodgs/UPSTREAM.md) (`twodgs/train.py`, then `twodgs/render.py`)
as subprocesses, with `twodgs/` as the working directory so their top-level imports resolve.
Test views stay held out (`--eval`). render.py only exports the held-out test renders
(--skip_mesh); the mesh comes from extract_mesh.py (GPU TSDF, because Open3D 0.18
segfaults with numpy 2 on Grace) and is written to <out>/mesh/fuse.ply and fuse_post.ply. A summary JSON records the
command lines, wall times and held-out PSNR of the 2DGS renders.

Object-scale defaults follow the 2DGS README's bounded (DTU) recipe:
median depth (--depth-ratio 1) and distortion loss weight 1000.

Example (GPU node, hktex env):
  python -m splatting_script.reconstruction.run_2dgs \
      --data experiments/teapot_multiview --out experiments/teapot_2dgs_30k --iterations 30000
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

TWODGS = Path(__file__).resolve().parent/'twodgs'


def psnr_dir(folder):
    """Mean PSNR between 2DGS's exported renders/ and gt/ PNGs (8-bit, whole image)."""
    from PIL import Image
    renders = sorted((folder/'renders').glob('*.png'))
    values = []
    for r in renders:
        a = np.asarray(Image.open(r), dtype=np.float64)/255
        b = np.asarray(Image.open(folder/'gt'/r.name), dtype=np.float64)/255
        values.append(-10*np.log10(max(np.mean((a-b)**2), 1e-12)))
    return (float(np.mean(values)) if values else None), len(values)


def run(cmd, log, cwd=TWODGS):
    """Run a step, logging everything; in a terminal also show its live output (2DGS tqdm bars)."""
    start = time.time()
    live = sys.stderr.isatty()
    with open(log, 'wb') as fh:
        process = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        while True:
            chunk = process.stdout.read1(4096)
            if not chunk:
                break
            fh.write(chunk)
            if live:
                sys.stderr.buffer.write(chunk); sys.stderr.buffer.flush()
        code = process.wait()
    if code:
        raise SystemExit('%s failed (exit %d); see %s' % (cmd[1], code, log))
    return time.time()-start


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--data', required=True, type=Path, help='NeRF-synthetic dataset folder')
    p.add_argument('--out', required=True, type=Path, help='2DGS model/output folder')
    p.add_argument('--iterations', type=int, default=30000, help='2DGS training iterations')
    p.add_argument('--depth-ratio', type=float, default=1.0)
    p.add_argument('--lambda-dist', type=float, default=1000.0)
    p.add_argument('--white-background', action='store_true')
    p.add_argument('--grid', type=int, default=512, help='TSDF grid resolution per axis')
    p.add_argument('--port', type=int, default=None, help='2DGS viewer port (default: derived from PID)')
    args = p.parse_args(argv)

    data, out = args.data.resolve(), args.out.resolve()
    if not (data/'transforms_train.json').exists():
        raise SystemExit('No transforms_train.json in %s' % data)
    out.mkdir(parents=True, exist_ok=True)
    port = args.port or 6009 + os.getpid() % 2000
    common = ['-s', str(data), '-m', str(out), '--depth_ratio', str(args.depth_ratio), '--eval']
    if args.white_background:
        common.append('--white_background')
    train = [sys.executable, 'train.py', *common, '--iterations', str(args.iterations),
             '--lambda_dist', str(args.lambda_dist), '--port', str(port), '--quiet',
             '--test_iterations', str(args.iterations), '--save_iterations', str(args.iterations)]
    render = [sys.executable, 'render.py', *common, '--iteration', str(args.iterations),
              '--skip_train', '--skip_mesh', '--quiet']
    extract = [sys.executable, '-B', '-m', 'splatting_script.reconstruction.extract_mesh',
               '--model', str(out), '--data', str(data), '--iteration', str(args.iterations),
               '--depth-ratio', str(args.depth_ratio), '--resolution', str(args.grid)]
    summary = dict(data=str(data), out=str(out), iterations=args.iterations,
                   depth_ratio=args.depth_ratio, lambda_dist=args.lambda_dist,
                   upstream='hbb1/2d-gaussian-splatting@f3e3b9f (vendored; np.uint8 image fix)',
                   train_cmd=train, render_cmd=render, extract_cmd=extract)
    # Resume: reuse a finished checkpoint and finished test renders (0 seconds = reused).
    test_dir = out/'test'/('ours_%d' % args.iterations)
    checkpoint = out/'point_cloud'/('iteration_%d' % args.iterations)/'point_cloud.ply'
    summary['train_seconds'] = 0.0 if checkpoint.is_file() else run(train, out/'train.log')
    renders = test_dir/'renders'
    summary['render_seconds'] = 0.0 if renders.is_dir() and any(renders.iterdir()) else run(render, out/'render.log')
    summary['extract_seconds'] = run(extract, out/'extract.log', cwd=Path(__file__).resolve().parents[2])
    summary['test_psnr_db'], summary['test_views'] = psnr_dir(test_dir)
    summary['mesh'] = str(out/'mesh'/'fuse_post.ply')
    summary['mesh_raw'] = str(out/'mesh'/'fuse.ply')
    with open(out/'reconstruction_summary.json', 'w') as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps({k: summary[k] for k in ('train_seconds', 'render_seconds', 'test_psnr_db', 'mesh')}))


if __name__ == '__main__':
    main()
