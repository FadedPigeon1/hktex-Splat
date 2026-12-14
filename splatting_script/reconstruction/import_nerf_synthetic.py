"""Import a NeRF-synthetic style image set into this project's y-up camera convention.

Input: a folder with transforms_train.json, transforms_test.json and the RGBA
images they name (file_path without extension, .png on disk), as written by
Blender's NeRF exporter, the NeRF-synthetic scenes or render_multiview.

Our look-at cameras, 2DGS reconstruction and image targets use y-up (see
render_multiview.look_at_c2w), and image_targets.frame_camera rejects cameras whose
up vector differs from the world-up look-at. The Blender scenes (lego, chair, ...)
are z-up. This tool detects the up axis from the cameras (or takes --up), rotates
z-up scenes by the rigid rotation (x, y, z) -> (x, z, -y), checks that each camera
has no roll, keeps every --test-stride-th test frame and symlinks the image folders
(nothing is copied).

    python -B -m splatting_script.reconstruction.import_nerf_synthetic \
      --scene data/nerf_synthetic/lego --out experiments/lego_multiview

Runs on the CPU in seconds (numpy only).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

ROTATIONS = {
    'y': np.eye(4),
    'z': np.array([[1., 0., 0., 0.],
                   [0., 0., 1., 0.],
                   [0., -1., 0., 0.],
                   [0., 0., 0., 1.]]),
}
DESCRIPTIONS = {'y': 'already y-up: unchanged', 'z': 'z-up -> y-up: (x, y, z) -> (x, z, -y)'}


def load_split(scene, split):
    path = Path(scene)/('transforms_%s.json' % split)
    if not path.is_file():
        raise FileNotFoundError('%s is missing (need transforms_train.json and transforms_test.json)' % path)
    return json.loads(path.read_text())


def detect_up(meta):
    """'y' or 'z': the world axis the camera up vectors point along on average."""
    ups = np.array([np.asarray(f['transform_matrix'], np.float64)[:3, 1] for f in meta['frames']])
    mean = ups.mean(0)
    axis = int(np.argmax(np.abs(mean)))
    if axis == 0 or mean[axis] <= 0:
        raise ValueError('Cameras are not upright along +y or +z (mean camera up %s); pass --up' % mean.round(3))
    return 'yz'[axis-1]


def convert(meta, stride, up):
    out = []
    for frame in meta['frames'][::stride]:
        c2w = ROTATIONS[up] @ np.asarray(frame['transform_matrix'], np.float64)
        right, cam_up = c2w[:3, 0], c2w[:3, 1]
        if abs(right[1]) > 1e-3 or cam_up[1] <= 0:
            raise ValueError('%s: camera has roll or is upside down; a world-up look-at '
                             'cannot represent it' % frame['file_path'])
        out.append(dict(frame, transform_matrix=c2w.tolist()))
    return dict(meta, frames=out)


def import_scene(scene, out, *, test_stride=None, up='auto', max_test=20):
    """Write out/transforms_{train,test}.json (y-up) and symlink the image folders.

    test_stride None keeps at most max_test test frames (evenly strided)."""
    scene, out = Path(scene).resolve(), Path(out)
    metas = {split: load_split(scene, split) for split in ('train', 'test')}
    if up == 'auto':
        up = detect_up(metas['train'])
    if test_stride is None:
        test_stride = max(1, -(-len(metas['test']['frames']) // max_test))
    if out.exists():
        raise FileExistsError('%s already exists' % out)
    out.mkdir(parents=True)
    summary = dict(scene=str(scene), up=up, rotation=DESCRIPTIONS[up], splits={})
    links = set()
    for split, stride in (('train', 1), ('test', test_stride)):
        meta = convert(metas[split], stride, up)
        (out/('transforms_%s.json' % split)).write_text(json.dumps(meta, indent=1))
        summary['splits'][split] = dict(frames=len(meta['frames']), stride=stride)
        for frame in meta['frames']:
            top = Path(frame['file_path']).parts
            top = top[1] if top[0] == '.' else top[0]
            links.add(top)
    for top in sorted(links):
        if not (scene/top).is_dir():
            raise FileNotFoundError('Image folder %s named by the transforms is missing' % (scene/top))
        os.symlink(scene/top, out/top, target_is_directory=True)
    (out/'import_receipt.json').write_text(json.dumps(summary, indent=1))
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scene', required=True, type=Path, help='NeRF-synthetic style folder')
    p.add_argument('--out', required=True, type=Path, help='new dataset folder')
    p.add_argument('--up', choices=('auto', 'y', 'z'), default='auto', help='world up axis of the input cameras')
    p.add_argument('--test-stride', type=int, default=None,
                   help='keep every Nth test frame (default: at most 20 test frames)')
    args = p.parse_args(argv)
    try:
        summary = import_scene(args.scene, args.out, test_stride=args.test_stride, up=args.up)
    except (FileExistsError, FileNotFoundError, ValueError) as error:
        p.error(str(error))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
