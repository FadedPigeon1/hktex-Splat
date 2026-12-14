"""Clean, simplify and score a reconstructed mesh before HKTex preprocessing.

Steps:
1. Merge vertices; drop degenerate faces, duplicate faces and small components
   (below --min-component of the largest one).
2. Make face winding consistent.
3. Quadric-decimate to --faces (fast_simplification through trimesh).
3b. With --relax N, N rounds of tangential relaxation: every interior vertex moves
   half-way to its neighbours' centroid within its tangent plane (connectivity kept,
   boundary vertices fixed). Marching-cubes meshes decimated only lightly keep their
   sliver triangles; those make the cotangent Laplacian ill-conditioned and can trap
   the original geodesic tracer in a cycle. Three rounds remove nearly all of them.
4. Report topology: manifold edges, watertightness, boundary edges, Euler number.
   HKTex's Laplacian eigenbasis needs an edge-manifold mesh.
5. With --gt, measure Chamfer distance, precision/recall/F-score and normal
   consistency against the ground-truth mesh, for both the input and the
   simplified mesh.

Writes <out>/<name>.glb and .ply plus prepare_receipt.json. The .ply carries no
appearance. The original HKTex loader requires a textured GLB, so the .glb gets a
placeholder: every vertex maps to one uniform mid-grey texel. It only satisfies the
loader (and gives a uniform initial colour). Appearance is learned from the images.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh


def load(path):
    mesh = trimesh.load(path, force='mesh', process=False)
    return trimesh.Trimesh(np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces), process=False)


def clean(mesh, min_component):
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:
        largest = max(len(p.faces) for p in parts)
        mesh = trimesh.util.concatenate([p for p in parts if len(p.faces) >= min_component*largest])
    trimesh.repair.fix_winding(mesh)
    return mesh


def relax(mesh, rounds):
    """Tangential relaxation; returns the new mesh and the mean/max vertex displacement."""
    import scipy.sparse as sp
    vertices, faces = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces)
    edges = np.sort(mesh.edges, axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    fixed = np.zeros(len(vertices), bool)
    fixed[unique[counts == 1].ravel()] = True
    e = mesh.edges_unique
    adjacency = sp.coo_matrix((np.ones(2*len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                              shape=(len(vertices),)*2).tocsr()
    degree = np.asarray(adjacency.sum(1)).ravel()
    moved = vertices.copy()
    for _ in range(rounds):
        normals = trimesh.Trimesh(moved, faces, process=False).vertex_normals
        step = adjacency @ moved/degree[:, None] - moved
        step -= (step*normals).sum(1, keepdims=True)*normals
        step[fixed] = 0
        moved = moved + 0.5*step
    shift = np.linalg.norm(moved - vertices, axis=1)
    return trimesh.Trimesh(moved, faces, process=False), dict(rounds=rounds, mean_shift=float(shift.mean()),
                                                              max_shift=float(shift.max()))


def topology(mesh):
    angles = np.degrees(mesh.face_angles.min(1))
    edges = np.sort(mesh.edges, axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return dict(vertices=len(mesh.vertices), faces=len(mesh.faces),
                components=len(mesh.split(only_watertight=False)),
                boundary_edges=int((counts == 1).sum()), nonmanifold_edges=int((counts > 2).sum()),
                watertight=bool(mesh.is_watertight), winding_consistent=bool(mesh.is_winding_consistent),
                euler_number=int(mesh.euler_number), area=float(mesh.area),
                **{'faces_min_angle_below_%gdeg' % t: int((angles < t).sum()) for t in (0.1, 1, 5)})


def compare(mesh, gt, samples=300000):
    from scipy.spatial import cKDTree
    pg, fg = trimesh.sample.sample_surface(gt, samples, seed=0)
    pr, fr = trimesh.sample.sample_surface(mesh, samples, seed=1)
    ng, nr = gt.face_normals[fg], mesh.face_normals[fr]
    dg, ig = cKDTree(pr).query(pg)
    dr, ir = cKDTree(pg).query(pr)
    out = dict(chamfer_mean=float((dg.mean()+dr.mean())/2), accuracy=float(dr.mean()),
               completeness=float(dg.mean()), area_ratio=float(mesh.area/gt.area),
               normal_consistency=float((np.abs((ng*nr[ig]).sum(1)).mean()+np.abs((nr*ng[ir]).sum(1)).mean())/2))
    for t in (0.005, 0.01, 0.02):
        precision, recall = float((dr < t).mean()), float((dg < t).mean())
        out['fscore@%g' % t] = 2*precision*recall/max(precision+recall, 1e-12)
        out['precision@%g' % t], out['recall@%g' % t] = precision, recall
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--mesh', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--name', required=True)
    p.add_argument('--faces', type=int, default=20000)
    p.add_argument('--min-component', type=float, default=0.01)
    p.add_argument('--gt', type=Path, default=None, help='ground-truth mesh for scoring (optional)')
    p.add_argument('--relax', type=int, default=0, help='rounds of tangential relaxation (removes slivers)')
    args = p.parse_args(argv)

    raw = load(args.mesh)
    cleaned = clean(raw.copy(), args.min_component)
    simplified = cleaned.simplify_quadric_decimation(face_count=args.faces)
    simplified = clean(trimesh.Trimesh(simplified.vertices, simplified.faces, process=False), args.min_component)
    relaxation = None
    if args.relax > 0:
        simplified, relaxation = relax(simplified, args.relax)
    receipt = dict(source=str(args.mesh), target_faces=args.faces,
                   **(dict(relaxation=relaxation) if relaxation is not None else {}),
                   glb_texture='placeholder: uniform grey (128,128,128), all UVs at (0.5, 0.5)',
                   input=topology(cleaned), simplified=topology(simplified))
    if args.gt is not None:
        gt = trimesh.load(args.gt, force='mesh')
        receipt['gt'] = str(args.gt)
        receipt['input_vs_gt'] = compare(cleaned, gt)
        receipt['simplified_vs_gt'] = compare(simplified, gt)
    args.out.mkdir(parents=True, exist_ok=True)
    from PIL import Image
    textured = simplified.copy()
    textured.visual = trimesh.visual.TextureVisuals(
        uv=np.full((len(textured.vertices), 2), 0.5),
        material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.new('RGB', (8, 8), (128, 128, 128)), metallicFactor=0., roughnessFactor=1.))
    textured.export(args.out/(args.name + '.glb'))
    simplified.export(args.out/(args.name + '.ply'))
    (args.out/'prepare_receipt.json').write_text(json.dumps(receipt, indent=1))
    print(json.dumps(receipt, indent=1))


if __name__ == '__main__':
    main()
