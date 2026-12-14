"""One command from posed photos to a trained HKS texture on the reconstructed mesh.

    # Show the plan and which stages are already done (CPU only, starts nothing):
    python -B -m splatting_script.reconstruction.photos_to_hks --images data/nerf_synthetic/lego

    # Run every stage that is not done yet (on a GPU node):
    python -B -m splatting_script.reconstruction.photos_to_hks --images data/nerf_synthetic/lego --execute

Input: a NeRF-synthetic style folder (transforms_train.json, transforms_test.json and
the RGBA PNGs they name), e.g. a Blender NeRF export, data/nerf_synthetic/<scene> or
render_multiview output. With --name NAME (default: the folder name) the stages are:

  1 import     experiments/NAME_multiview        y-up cameras, <= 20 test views, images symlinked
  2 2dgs       experiments/NAME_2dgs_<K>k        2DGS training + TSDF mesh (run_2dgs)
  3 mesh       data/NAME_recon/prepared/          cleaned, decimated mesh (prepare_mesh)
  4 register   splatting_script/configs/NAME_recon_training.yaml, data/NAME_recon/{cameras,asset}.json
  5 spectral   data/NAME_recon/prepared/NAME_recon_eigen_albo_principal_curvatures.pt
  6 train      experiments/NAME_recon_images      HKTex/HKS appearance from the photos (train_surface)

Every stage is skipped when its output already exists, so an interrupted run resumes
where it stopped; delete a stage's output to redo it (and the later stages that use it).
--stop-after STAGE ends early, e.g. after the mesh to inspect it. Extra arguments after
`--` go to train_surface (e.g. `-- --kernel-budget fixed`). --asset names a second mesh
from the same photos and 2DGS run (e.g. `--asset lego_recon_60k --faces 60000`).

The new asset is then usable like any other: `train_surface --asset NAME_recon ...`.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STAGES = ('import', '2dgs', 'mesh', 'register', 'spectral', 'train')
TEMPLATE = 'teapot_recon'   # config recipe and evaluation views reused for new assets
MAX_TRACE_STEPS = 10000     # triangles one geodesic kernel move may cross


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def layout(args):
    name, asset = args.name, args.asset or args.name + '_recon'
    prepared = ROOT/'data'/asset/'prepared'
    return dict(
        name=name, asset=asset,
        dataset=ROOT/'experiments'/(name + '_multiview'),
        gs=ROOT/'experiments'/('%s_2dgs_%dk' % (name, args.gs_iterations // 1000)),
        prepared=prepared, glb=prepared/(asset + '.glb'),
        spectral=prepared/(asset + '_eigen_albo_principal_curvatures.pt'),
        config=ROOT/'splatting_script/configs'/(asset + '_training.yaml'),
        cameras=ROOT/'data'/asset/'cameras.json', record=ROOT/'data'/asset/'asset.json',
        train=args.output or ROOT/'experiments'/(asset + '_images'))


def done(stage, L):
    return {'import': (L['dataset']/'transforms_train.json').is_file(),
            '2dgs': (L['gs']/'reconstruction_summary.json').is_file(),
            'mesh': L['glb'].is_file() and (L['prepared']/'prepare_receipt.json').is_file(),
            'register': all(L[k].is_file() for k in ('config', 'cameras', 'record')),
            'spectral': L['spectral'].is_file(),
            'train': (L['train']/'comparison.md').is_file()}[stage]


def output_of(stage, L):
    return {'import': L['dataset'], '2dgs': L['gs'], 'mesh': L['prepared'],
            'register': L['config'], 'spectral': L['spectral'], 'train': L['train']}[stage]


def run(command, log):
    """Run one stage in a child process, streaming its output and keeping a log."""
    print('  $ ' + ' '.join(str(c) for c in command), flush=True)
    start = time.time()
    with open(log, 'w') as fh:
        child = subprocess.Popen([str(c) for c in command], cwd=ROOT, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, bufsize=1,
                                 env=dict(os.environ, PYTHONUNBUFFERED='1'))
        for line in child.stdout:
            fh.write(line)
            if not any(noise in line for noise in ('it/s]', 's/it]', 'jitc', 'UserWarning', '_warn_once')):
                sys.stdout.write('  | ' + line)
        child.wait()
    if child.returncode:
        raise SystemExit('Stage failed (exit %d); full log: %s' % (child.returncode, log))
    return time.time() - start


def register(L):
    """Write the training config, evaluation cameras and mesh checksum record."""
    glb_sha = sha256(L['glb'])
    if L['record'].is_file():
        recorded = json.loads(L['record'].read_text())['mesh_sha256']
        if recorded != glb_sha:
            raise SystemExit('%s no longer matches the recorded checksum in %s. Delete that record, '
                             'the spectral archive and the training output to re-register.' % (L['glb'], L['record']))
    template = (ROOT/'splatting_script/configs'/(TEMPLATE + '_training.yaml')).read_text()
    old = 'data/%s/prepared/%s.glb' % (TEMPLATE, TEMPLATE)
    new = 'data/%s/prepared/%s.glb' % (L['asset'], L['asset'])
    if template.count(old) != 2:
        raise SystemExit('Template config %s changed shape; expected two mesh paths' % TEMPLATE)
    tracer = '    n_debug_traces: 10\n'
    if template.count(tracer) != 1:
        raise SystemExit('Template config %s changed shape; expected one tracer block' % TEMPLATE)
    # Bound each geodesic walk: the GPU tracer default is unbounded, and a walk caught
    # cycling on a sliver triangle of a reconstructed mesh never returns.
    template = template.replace(tracer, tracer + '    # Bound each geodesic walk (the GPU tracer default is unbounded); a walk caught\n'
                                '    # cycling on a sliver triangle of a reconstructed mesh otherwise never returns.\n'
                                '    max_iterations: %d\n' % MAX_TRACE_STEPS)
    lines = template.replace(old, new).split('\n')
    lines[0] = ('# %s reconstructed from photos with 2DGS by splatting_script.reconstruction.photos_to_hks; '
                'otherwise the %s recipe.' % (L['name'], TEMPLATE))
    if not L['config'].is_file():
        L['config'].write_text('\n'.join(lines))
    if not L['cameras'].is_file():
        cameras = json.loads((ROOT/'data'/TEMPLATE/'cameras.json').read_text())
        cameras['description'] = ('%s (reconstructed) unit-normalized mesh views; original loader '
                                  'normalization and common camera trajectory.' % L['name'])
        L['cameras'].write_text(json.dumps(cameras, indent=2) + '\n')
    if not L['record'].is_file():
        L['record'].write_text(json.dumps(dict(stem=L['asset'], mesh_sha256=glb_sha,
            source='splatting_script.reconstruction.photos_to_hks',
            dataset=str(L['dataset'].relative_to(ROOT))), indent=1) + '\n')


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = argv[argv.index('--')+1:] if '--' in argv else []
    argv = argv[:argv.index('--')] if '--' in argv else argv
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--images', required=True, type=Path, help='NeRF-synthetic style folder of posed RGBA photos')
    p.add_argument('--name', help='short name (default: the images folder name); the asset is NAME_recon')
    p.add_argument('--asset', help='asset name instead of NAME_recon, e.g. a second mesh size from the same '
                                   '2DGS run: --asset NAME_recon_60k --faces 60000')
    p.add_argument('--execute', action='store_true', help='run the pending stages (otherwise only show the plan)')
    p.add_argument('--stop-after', choices=STAGES, default='train')
    p.add_argument('--up', choices=('auto', 'y', 'z'), default='auto', help='world up axis of the input cameras')
    p.add_argument('--gs-iterations', type=int, default=30000, help='2DGS iterations')
    p.add_argument('--white-background', action='store_true', help='2DGS white background')
    p.add_argument('--faces', type=int, default=20000, help='faces after decimation')
    p.add_argument('--gt-mesh', type=Path, help='optional ground-truth mesh to score the reconstruction')
    p.add_argument('--relax', type=int, default=3,
                   help='rounds of tangential relaxation after decimation (removes sliver triangles; 0 = off)')
    p.add_argument('--iterations', type=int, default=5000, help='training updates per method (train_surface --iterations)')
    p.add_argument('--backend', choices=('both', 'native', 'hybrid'), default='both',
                   help='both = original HKTex and HKS side by side; hybrid = HKS only')
    p.add_argument('--view-dependence', choices=('off', 'sh1', 'sh2'), default='off',
                   help='view-dependent colour (spherical harmonics) for shiny photo sets')
    p.add_argument('--preset', default='splat-128', help='train_surface preset')
    p.add_argument('--output', type=Path, help='training output (default experiments/NAME_recon_images)')
    args = p.parse_args(argv)
    images = args.images.resolve()
    args.name = args.name or images.name.removesuffix('_multiview')
    for value in (args.name, args.asset or 'x'):
        if not value.replace('_', '').isalnum():
            p.error('--name/--asset must be letters, digits and underscores')
    L = layout(args)
    last = STAGES.index(args.stop_after)

    print('photos_to_hks: %s -> asset %s' % (images, L['asset']))
    for stage in STAGES[:last+1]:
        state = 'done' if done(stage, L) else ('run' if args.execute else 'pending')
        print('  %-9s %-8s %s' % (stage, state, output_of(stage, L)))
    if not args.execute:
        print('Nothing started. Add --execute (on a GPU node) to run the pending stages.')
        return 0
    if L['train'].exists() and not done('train', L) and last == STAGES.index('train'):
        p.error('%s exists without comparison.md (an interrupted run?); delete it or pass --output' % L['train'])

    py = [sys.executable, '-B', '-m']
    logs = ROOT/'experiments'/(L['asset'] + '_pipeline_logs')
    logs.mkdir(parents=True, exist_ok=True)
    record = dict(images=str(images), asset=L['asset'], stages={})
    for stage in STAGES[:last+1]:
        if done(stage, L):
            print('[%s] done, skipping' % stage)
            continue
        print('[%s] running' % stage, flush=True)
        log = logs/(stage + '.log')
        if stage == 'import':
            from splatting_script.reconstruction.import_nerf_synthetic import import_scene
            start = time.time()
            summary = import_scene(images, L['dataset'], up=args.up)
            print('  up axis %s; %d train / %d test views' % (summary['up'], summary['splits']['train']['frames'],
                                                             summary['splits']['test']['frames']))
            seconds = time.time() - start
        elif stage == '2dgs':
            command = py + ['splatting_script.reconstruction.run_2dgs', '--data', L['dataset'], '--out', L['gs'],
                            '--iterations', args.gs_iterations] + (['--white-background'] if args.white_background else [])
            seconds = run(command, log)
        elif stage == 'mesh':
            command = py + ['splatting_script.reconstruction.prepare_mesh', '--mesh', L['gs']/'mesh'/'fuse_post.ply',
                            '--out', L['prepared'], '--name', L['asset'], '--faces', args.faces, '--relax', args.relax]
            seconds = run(command + (['--gt', args.gt_mesh] if args.gt_mesh else []), log)
        elif stage == 'register':
            start = time.time()
            register(L)
            seconds = time.time() - start
        elif stage == 'spectral':
            seconds = run(py + ['hktex_splatting.prepare_assets', '--asset', L['asset'], '--precompute', '--execute'], log)
        elif stage == 'train':
            command = py + ['splatting_script.experiments.train_surface', '--preset', args.preset, '--asset', L['asset'],
                            '--backend', args.backend, '--lighting', 'none', '--image-dataset', L['dataset'],
                            '--iterations', args.iterations, '--view-dependence', args.view_dependence,
                            '--execute', '--output', L['train'], *extra]
            seconds = run(command, log)
        record['stages'][stage] = round(seconds, 1)
        print('[%s] finished in %.0f s' % (stage, seconds), flush=True)
    (logs/'pipeline_receipt.json').write_text(json.dumps(record, indent=1))
    print('Done. Asset %s; config %s' % (L['asset'], L['config'].relative_to(ROOT)))
    if done('train', L):
        print('Training report: %s' % (L['train']/'comparison.md'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
