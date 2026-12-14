"""Extract a mesh from a trained 2DGS model with GPU TSDF fusion.

Replaces 2DGS's Open3D TSDF step. On Grace (glibc 2.28) the only installable Open3D
is 0.18, which segfaults when integrating numpy-2 images. The method is the same as
2DGS's bounded extraction: render the median surface depth (`surf_depth`,
depth_ratio=1) from every training camera and fuse the truncated signed distances
into a voxel grid. Then run marching cubes, restricted to observed voxels, and keep
the large connected components. Background pixels are masked with the dataset's own
alpha, so silhouettes come from the images. The grid covers the bounding sphere
recorded by render_multiview (or --centre/--radius; for photo sets without that
receipt, the sphere around the opaque 2DGS Gaussians inside the photos' visual
hull), padded by 10%.

Outputs (in <model>/mesh/): fuse.ply (raw) and fuse_post.ply (components with
at least --min-component of the largest component's faces), plus mesh_receipt.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

TWODGS = Path(__file__).resolve().parent/'twodgs'


def load_model(model_path, data_path, iteration, depth_ratio):
    sys.path.insert(0, str(TWODGS))
    from argparse import ArgumentParser
    from arguments import ModelParams, PipelineParams, get_combined_args
    from scene import Scene
    from gaussian_renderer import render, GaussianModel
    parser = ArgumentParser()
    model, pipeline = ModelParams(parser, sentinel=True), PipelineParams(parser)
    parser.add_argument('--iteration', type=int, default=-1)
    argv, sys.argv = sys.argv, ['extract_mesh', '-m', str(model_path), '-s', str(data_path),
                                '--depth_ratio', str(depth_ratio), '--iteration', str(iteration)]
    try:
        args = get_combined_args(parser)
    finally:
        sys.argv = argv
    dataset, pipe = model.extract(args), pipeline.extract(args)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
    return scene, gaussians, pipe, render


def gt_alpha(data_path, split, name):
    from PIL import Image
    img = np.asarray(Image.open(Path(data_path)/split/(name + '.png')).convert('RGBA'))
    return torch.from_numpy(img[..., 3].astype(np.float32)/255)


@torch.no_grad()
def fuse(cameras, depth_of, alpha_of, centre, half, resolution, trunc_voxels, carve=True, chunk=1 << 22):
    device = 'cuda'
    voxel = 2*half/resolution
    trunc = trunc_voxels*voxel
    n = resolution
    tsdf = torch.ones(n**3, device=device)
    weight = torch.zeros(n**3, device=device)
    axis = torch.arange(n, device=device, dtype=torch.float32)
    origin = torch.as_tensor(centre, device=device, dtype=torch.float32) - half + voxel/2
    for cam in cameras:
        depth = depth_of(cam).to(device)
        mask = alpha_of(cam).to(device) >= 0.5
        depth = torch.where(mask, depth, torch.zeros_like(depth))
        H, W = depth.shape
        fx = W/(2*np.tan(cam.FoVx/2))
        fy = H/(2*np.tan(cam.FoVy/2))
        view = cam.world_view_transform.to(device)              # row-vector convention: p_cam = [p,1] @ view
        for start in range(0, n**3, chunk):
            idx = torch.arange(start, min(start + chunk, n**3), device=device)
            i, j, k = idx//(n*n), (idx//n) % n, idx % n
            p = torch.stack((axis[i], axis[j], axis[k]), 1)*voxel + origin
            pc = torch.cat((p, torch.ones_like(p[:, :1])), 1) @ view
            z = pc[:, 2]
            u = (fx*pc[:, 0]/z.clamp_min(1e-8) + W/2).floor().long()
            v = (fy*pc[:, 1]/z.clamp_min(1e-8) + H/2).floor().long()
            inside = (z > 1e-6) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            d = torch.zeros_like(z)
            d[inside] = depth[v[inside], u[inside]]
            sdf = d - z
            update = inside & (d > 0) & (sdf >= -trunc)
            # Pixels the images mark as background carve the voxels they see (free space).
            free = inside & (d == 0) & carve
            value = torch.where(update, (sdf/trunc).clamp(-1, 1), torch.ones_like(sdf))
            use = update | free
            ui = idx[use]
            w = weight[ui]
            tsdf[ui] = (tsdf[ui]*w + value[use])/(w + 1)
            weight[ui] = w + 1
    return tsdf.view(n, n, n), weight.view(n, n, n), voxel, origin.cpu().numpy()


def gaussian_bounds(gaussians, cameras, alpha_of, min_opacity=0.5, agree=0.95, keep=0.999):
    """Bounding sphere of the opaque Gaussians inside the photos' visual hull.

    2DGS keeps dark background floaters far from the object (harmless on a black
    background, but they would inflate the TSDF grid several times over). A Gaussian
    counts as object only if it projects onto alpha >= 0.5 in at least `agree` of the
    training views that see it."""
    xyz = gaussians.get_xyz.detach()
    xyz = xyz[gaussians.get_opacity.detach()[:, 0] >= min_opacity]
    seen = torch.zeros(len(xyz), device=xyz.device)
    inside_hull = torch.zeros(len(xyz), device=xyz.device)
    homogeneous = torch.cat((xyz, torch.ones_like(xyz[:, :1])), 1)
    for cam in cameras:
        mask = alpha_of(cam).to(xyz.device) >= 0.5
        H, W = mask.shape
        fx, fy = W/(2*np.tan(cam.FoVx/2)), H/(2*np.tan(cam.FoVy/2))
        pc = homogeneous @ cam.world_view_transform.to(xyz.device)
        z = pc[:, 2]
        u = (fx*pc[:, 0]/z.clamp_min(1e-8) + W/2).floor().long()
        v = (fy*pc[:, 1]/z.clamp_min(1e-8) + H/2).floor().long()
        inside = (z > 1e-6) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        seen += inside
        hit = torch.zeros_like(inside)
        hit[inside] = mask[v[inside], u[inside]]
        inside_hull += hit
    xyz = xyz[(seen > 0) & (inside_hull >= agree*seen)].double()
    if len(xyz) < 100:
        raise ValueError('Too few Gaussians inside the visual hull to bound the object; pass --centre/--radius')
    lo, hi = torch.quantile(xyz, 1 - keep, dim=0), torch.quantile(xyz, keep, dim=0)
    centre = (lo + hi)/2
    radius = torch.quantile((xyz - centre).norm(dim=1), keep)
    return centre.cpu().numpy().tolist(), float(radius)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--model', required=True, type=Path, help='2DGS output folder (-m)')
    p.add_argument('--data', required=True, type=Path, help='NeRF-synthetic dataset folder')
    p.add_argument('--iteration', type=int, default=-1)
    p.add_argument('--depth-ratio', type=float, default=1.0)
    p.add_argument('--resolution', type=int, default=512)
    p.add_argument('--trunc-voxels', type=float, default=4.0)
    p.add_argument('--centre', type=float, nargs=3, default=None)
    p.add_argument('--radius', type=float, default=None)
    p.add_argument('--min-component', type=float, default=0.01)
    p.add_argument('--min-views', type=int, default=10, help='votes needed for a voxel to count as observed')
    p.add_argument('--no-carve', action='store_true', help='do not mark background-pixel voxels as free space')
    p.add_argument('--out-dir', type=Path, default=None, help='default: <model>/mesh')
    args = p.parse_args(argv)

    start = time.time()
    scene, gaussians, pipe, render = load_model(args.model, args.data, args.iteration, args.depth_ratio)
    if args.centre is not None and args.radius is not None:
        centre, radius, bounds = args.centre, args.radius, 'command line'
    elif (args.data/'render_receipt.json').is_file():
        receipt = json.loads((args.data/'render_receipt.json').read_text())
        centre, radius, bounds = receipt['centre'], receipt['bounding_radius'], 'render_receipt.json'
    else:
        alpha_hull = lambda cam: gt_alpha(args.data, 'train', cam.image_name)  # noqa: E731
        centre, radius = gaussian_bounds(gaussians, scene.getTrainCameras(), alpha_hull)
        bounds = 'opaque 2DGS Gaussians inside the photos\' visual hull (farthest 0.1% dropped)'
    print('Bounding sphere from %s: centre %s, radius %.4f' % (bounds, np.round(centre, 4).tolist(), radius))
    half = 1.1*radius
    background = torch.zeros(3, device='cuda')
    cameras = scene.getTrainCameras()
    depth_of = lambda cam: render(cam, gaussians, pipe, background)['surf_depth'][0]
    alpha_of = lambda cam: gt_alpha(args.data, 'train', cam.image_name)
    tsdf, weight, voxel, origin = fuse(cameras, depth_of, alpha_of, centre, half,
                                       args.resolution, args.trunc_voxels, carve=not args.no_carve)
    fuse_seconds = time.time() - start

    from skimage import measure
    import trimesh
    # A voxel counts as observed only if at least --min-views cameras voted for it. Voxels
    # just behind the band otherwise get a few spurious positive votes (depth discontinuities)
    # and no negative ones, which creates a false inner shell at about the truncation depth.
    volume, observed = tsdf.cpu().numpy(), (weight >= args.min_views).cpu().numpy()
    verts, faces, _, _ = measure.marching_cubes(volume, level=0.0, spacing=(voxel,)*3, mask=observed)
    verts = verts + origin
    mesh = trimesh.Trimesh(verts, faces, process=True)
    out = args.out_dir or args.model/'mesh'
    out.mkdir(exist_ok=True)
    mesh.export(out/'fuse.ply')
    parts = mesh.split(only_watertight=False)
    largest = max(len(c.faces) for c in parts)
    keep = [c for c in parts if len(c.faces) >= args.min_component*largest]
    post = trimesh.util.concatenate(keep)
    post.export(out/'fuse_post.ply')
    summary = dict(model=str(args.model), data=str(args.data), iteration=scene.loaded_iter,
                   depth_ratio=args.depth_ratio, resolution=args.resolution, voxel_size=voxel,
                   trunc=args.trunc_voxels*voxel, carve=not args.no_carve, min_views=args.min_views, centre=list(map(float, centre)), half_extent=half, bounds=bounds,
                   cameras=len(cameras), raw_faces=len(mesh.faces), components=len(parts),
                   kept_components=len(keep), post_faces=len(post.faces), post_vertices=len(post.vertices),
                   fuse_seconds=fuse_seconds, total_seconds=time.time() - start,
                   method='GPU TSDF of 2DGS surf_depth with dataset-alpha masking; skimage marching cubes on observed voxels')
    (out/'mesh_receipt.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ('post_faces', 'kept_components', 'total_seconds')}))


if __name__ == '__main__':
    main()
