"""Render a textured mesh from many cameras with Mitsuba for image-based reconstruction.

Writes a NeRF-synthetic ("Blender") dataset that 2DGS reads directly:
transforms_train.json / transforms_test.json, RGBA PNGs (alpha = coverage),
plus the exported scene and a metadata receipt. The ground-truth mesh stays
known, so the reconstructed geometry and appearance can be scored later.

Cameras sit on a sphere around the mesh's bounding-box centre and look at it.
Training views use a Fibonacci sphere. Test views use a rotated Fibonacci set,
so no test camera repeats a training camera. Lighting is a uniform environment
plus a path tracer: diffuse surfaces show their texture, and concave regions
darken from occlusion. Run on a GPU node (variant cuda_ad_rgb); the LLVM
variants are unavailable on Grace.

Example:
  python -m splatting_script.reconstruction.render_multiview \
      --mesh data/teapot/prepared/teapot.glb --out experiments/teapot_multiview
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def fibonacci_directions(count, offset=0.0):
    """Nearly uniform unit directions; `offset` rotates the set about +y."""
    i = np.arange(count) + 0.5
    y = 1 - 2*i/count                                  # avoids the exact poles
    r = np.sqrt(np.clip(1 - y*y, 0, 1))
    phi = math.pi*(3 - math.sqrt(5))*i + offset
    return np.stack((r*np.cos(phi), y, r*np.sin(phi)), 1)


def look_at_c2w(origin, target, up=(0., 1., 0.)):
    """OpenGL/Blender camera-to-world: columns right, up, back, position."""
    forward = target - origin
    forward /= np.linalg.norm(forward)
    up = np.asarray(up, float)
    if abs(forward @ up) > 0.999:
        up = np.array([0., 0., 1.])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, forward)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, true_up, -forward, origin
    return c2w, true_up


def export_scene(mesh_path, out):
    """GLB -> OBJ + texture PNG that Mitsuba's OBJ loader reads."""
    import trimesh
    scene = trimesh.load(mesh_path)
    meshes = list(scene.geometry.values()) if hasattr(scene, 'geometry') else [scene]
    if len(meshes) != 1:
        raise ValueError('Expected exactly one textured mesh, found %d' % len(meshes))
    # Apply node transforms (identity for the prepared assets) without merging visuals.
    mesh = scene.to_geometry() if hasattr(scene, 'to_geometry') else scene
    texture = getattr(getattr(mesh.visual, 'material', None), 'baseColorTexture', None)
    uv = getattr(mesh.visual, 'uv', None)
    if texture is None or uv is None:
        raise ValueError('Mesh needs UVs and a base colour texture')
    out.mkdir(parents=True, exist_ok=True)
    texture.convert('RGB').save(out/'albedo.png')
    v, f = mesh.vertices, mesh.faces
    with open(out/'mesh.obj', 'w') as fh:
        fh.write('# exported by render_multiview.py\n')
        np.savetxt(fh, v, fmt='v %.9g %.9g %.9g')
        np.savetxt(fh, uv, fmt='vt %.9g %.9g')
        idx = f + 1
        np.savetxt(fh, np.repeat(idx, 2, axis=1)[:, [0, 1, 2, 3, 4, 5]], fmt='f %d/%d %d/%d %d/%d')
    return mesh


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--mesh', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--train-views', type=int, default=100)
    p.add_argument('--test-views', type=int, default=20)
    p.add_argument('--resolution', type=int, default=800)
    p.add_argument('--fov-x', type=float, default=40.0, help='horizontal field of view, degrees')
    p.add_argument('--distance-scale', type=float, default=1.05,
                   help='camera distance = scale * bounding radius / sin(fov/2)')
    p.add_argument('--spp', type=int, default=256)
    p.add_argument('--max-depth', type=int, default=4)
    p.add_argument('--variant', default='cuda_ad_rgb')
    args = p.parse_args(argv)

    import mitsuba as mi
    mi.set_variant(args.variant)

    scene_dir = args.out/'scene'
    mesh = export_scene(args.mesh, scene_dir)
    lo, hi = mesh.bounds
    centre = (lo + hi)/2
    radius = float(np.linalg.norm(hi - lo)/2)
    fov = math.radians(args.fov_x)
    distance = args.distance_scale*radius/math.sin(fov/2)

    base = {
        'type': 'scene',
        'integrator': {'type': 'path', 'max_depth': args.max_depth, 'hide_emitters': True},
        'light': {'type': 'constant', 'radiance': {'type': 'rgb', 'value': 1.0}},
        'object': {
            'type': 'obj', 'filename': str(scene_dir/'mesh.obj'), 'face_normals': False,
            'bsdf': {'type': 'twosided', 'material': {'type': 'diffuse', 'reflectance': {
                'type': 'bitmap', 'filename': str(scene_dir/'albedo.png'), 'raw': False}}},
        },
    }
    scene = mi.load_dict(base)

    def sensor(origin, up):
        return mi.load_dict({
            'type': 'perspective', 'fov': args.fov_x, 'fov_axis': 'x',
            'near_clip': max(1e-3, distance - 2*radius)*0.5, 'far_clip': distance + 4*radius,
            'to_world': mi.ScalarTransform4f().look_at(origin=origin.tolist(), target=centre.tolist(), up=up.tolist()),
            'sampler': {'type': 'independent', 'sample_count': args.spp},
            'film': {'type': 'hdrfilm', 'width': args.resolution, 'height': args.resolution,
                     'pixel_format': 'rgba', 'rfilter': {'type': 'gaussian'}},
        })

    splits = {'train': fibonacci_directions(args.train_views),
              'test': fibonacci_directions(args.test_views, offset=0.5*math.pi*(3-math.sqrt(5)))}
    for split, directions in splits.items():
        (args.out/split).mkdir(parents=True, exist_ok=True)
        frames = []
        for i, d in enumerate(directions):
            origin = centre + distance*d
            c2w, up = look_at_c2w(origin, centre)
            image = mi.render(scene, sensor=sensor(origin, up), seed=i + (0 if split == 'train' else 100003))
            bitmap = mi.Bitmap(image, channel_names=['R', 'G', 'B', 'A'])
            bitmap = bitmap.convert(mi.Bitmap.PixelFormat.RGBA, mi.Struct.Type.UInt8, srgb_gamma=True)
            name = 'r_%03d' % i
            bitmap.write(str(args.out/split/(name + '.png')))
            frames.append({'file_path': './%s/%s' % (split, name), 'transform_matrix': c2w.tolist()})
        with open(args.out/('transforms_%s.json' % split), 'w') as fh:
            json.dump({'camera_angle_x': fov, 'frames': frames}, fh, indent=1)
        print('%s: %d views' % (split, len(frames)), flush=True)

    digest = hashlib.sha256(args.mesh.read_bytes()).hexdigest()
    receipt = dict(mesh=str(args.mesh), mesh_sha256=digest, vertices=len(mesh.vertices), faces=len(mesh.faces),
                   centre=centre.tolist(), bounding_radius=radius, camera_distance=distance,
                   fov_x_degrees=args.fov_x, resolution=args.resolution, spp=args.spp,
                   max_depth=args.max_depth, variant=args.variant, train_views=args.train_views,
                   test_views=args.test_views, lighting='uniform constant environment, radiance 1',
                   bsdf='two-sided diffuse with base colour texture', convention='NeRF-synthetic OpenGL c2w')
    with open(args.out/'render_receipt.json', 'w') as fh:
        json.dump(receipt, fh, indent=1)


if __name__ == '__main__':
    main()
