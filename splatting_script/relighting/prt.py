"""Precomputed radiance transfer (sky shadows / AO) and per-pixel light visibility.

Implements the shading contract of splatting_script/relighting/sh.py for the
2DGS-reconstructed teapot. Everything is in the RAW mesh space, which equals the
render/world space of experiments/teapot_multiview (+y up). HKTex training uses the
normalised space (p + t) * s; directions (normals, SH, directional lights) are
invariant under that similarity, positions (point lights, hit points) are not.

Conventions
-----------
* Mesh: data/teapot_recon/prepared/teapot_recon.ply loaded with trimesh
  (process=False). Its vertex and face order equal the .glb after HKTex's
  merge_vertices (checked), so vertex/face ids match the training mesh.
* Normals: AREA-weighted vertex normals, i.e. the normalised sum of the unnormalised
  face cross products of the adjacent faces (``area_weighted_normals``). The same
  normals are stored in transfer.npz and used for the visibility normals.
* Transfer: T_k(v) = (1/pi) int_H V(x,w) max(0,n.w) Y_k(w) dw, estimated with
  COSINE-weighted sampling (pdf = cos/pi, so T_k = mean_i V_i Y_k(w_i)) from a
  Hammersley point set with a per-vertex Cranley-Patterson shift (seeded).
  Rays start at x + eps*n, eps = eps_rel * bbox diagonal (default 1e-3, i.e.
  2.4e-3 world units, ~10% of the mean edge length).
  ``ao`` is the cosine-weighted visibility fraction (1 = unoccluded,
  ao = T_0 / Y_0), ``T_unshadowed`` the analytic sh.unshadowed_transfer(n).
* Cameras: NeRF/Blender c2w, square images, fov from camera_angle_x. To match
  training pixels exactly the ray basis is HKTex's look-at basis
  (right = forward x world-up, up = right x forward, forward = -c2w[:, 2]), as in
  hktex_splatting/rendering/camera_raster.perspective_camera_basis; it equals the
  c2w columns to < 1e-6 for this dataset (reported by the CLI). Pixel (row i, col j),
  rows top-down, ray through the pixel centre:
      ndc_x = 2 (j + 0.5)/W - 1,  ndc_y = 1 - 2 (i + 0.5)/H,
      d ~ forward + ndc_x tan(fov_x/2) right + ndc_y tan(fov_y/2) up.
  This is nvdiffrast's pixel-centre convention after CudaMeshRaster.decode's
  vertical flip.
* Light visibility: shadow ray from hit + eps*n_geo (geometric face normal turned to
  the camera side) towards the light; directional maxt = inf, point maxt = 0.999 d.
  Pure ray test, no extra n.w clamp (the shade() cosine uses the interpolated normal).
* Barycentrics are stored in vertex order (w0, w1, w2) with
  p = sum_k w_k * vertices[faces[f, k]], the same as camera_supervision's
  (u, v, 1-u-v) use of nvdiffrast output.

Preset schema (JSON):
    {"sky_sh": [[r,g,b] x 9],            # optional, linear radiance SH (sh.py order)
     "lights": [{"type": "directional", "direction": [x,y,z],   # towards the light
                 "irradiance": [r,g,b]},
                {"type": "point", "position": [x,y,z],          # raw render space
                 "intensity": [r,g,b]}]}
Extra keys are ignored. Light order in the visibility file is the "lights" order.

CLI
---
    python -m splatting_script.relighting.prt transfer [--rays 1024] [--eps-rel 1e-3]
    python -m splatting_script.relighting.prt visibility --preset PATH [--preset PATH ...]
        [--splits train test] [--resolution 128]
    python -m splatting_script.relighting.prt verify [--preset PATH]   (self tests)
    python -m splatting_script.relighting.prt all --preset PATH ...
Outputs: experiments/teapot_prt/transfer.npz and
experiments/teapot_prt/visibility_<preset>_<split>_<res>.npz where <preset> is the
preset file's parent folder name (experiments/teapot_lit/<preset>/preset.json) or its
file stem otherwise.

shade() is pure numpy/torch (no Mitsuba) and can be imported by the trainer.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from splatting_script.relighting.sh import sh_basis, unshadowed_transfer, C0  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MESH = ROOT / 'data/teapot_recon/prepared/teapot_recon.ply'
DATASET = ROOT / 'experiments/teapot_multiview'
OUT = ROOT / 'experiments/teapot_prt'
DEFAULT_EPS_REL = 1e-3


# ----------------------------------------------------------------------------- mesh
def load_mesh(path=MESH):
    import trimesh
    mesh = trimesh.load(str(path), process=False, force='mesh')
    return np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64)


def face_cross(vertices, faces):
    c = vertices[faces]
    return np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])


def area_weighted_normals(vertices, faces):
    cross = face_cross(vertices, faces)
    n = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(n, faces[:, k], cross)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)


def bbox_diagonal(vertices):
    return float(np.linalg.norm(vertices.max(0) - vertices.min(0)))


# -------------------------------------------------------------------------- mitsuba
_SCENES = {}


def init_mitsuba(variant=None):
    import mitsuba as mi
    if mi.variant() is None:
        for v in ([variant] if variant else ['cuda_ad_rgb', 'llvm_ad_rgb', 'scalar_rgb']):
            try:
                mi.set_variant(v)
                break
            except Exception:
                continue
    return mi


def mitsuba_mesh(mi, vertices, faces, normals=None, bsdf=None, name='mesh'):
    """mi.Mesh with exactly our vertex/face order (prim_index == face id)."""
    props = mi.Properties()
    if bsdf is not None:
        props['bsdf'] = bsdf
    m = mi.Mesh(name, len(vertices), len(faces), props=props, has_vertex_normals=normals is not None)
    params = mi.traverse(m)
    params['vertex_positions'] = mi.Float(np.ascontiguousarray(vertices, np.float32).ravel())
    params['faces'] = mi.UInt32(np.ascontiguousarray(faces, np.uint32).ravel())
    if normals is not None:
        params['vertex_normals'] = mi.Float(np.ascontiguousarray(normals, np.float32).ravel())
    params.update()
    return m


def occlusion_scene(vertices, faces):
    mi = init_mitsuba()
    key = (id(vertices), len(vertices), len(faces), float(vertices.sum()))
    if key not in _SCENES:
        _SCENES.clear()
        _SCENES[key] = mi.load_dict({'type': 'scene', 'mesh': mitsuba_mesh(mi, vertices, faces)})
    return _SCENES[key]


def _rays(mi, origins, dirs, maxt=None):
    o = np.ascontiguousarray(origins, np.float32)
    d = np.ascontiguousarray(dirs, np.float32)
    ray = mi.Ray3f(mi.Point3f(o[:, 0], o[:, 1], o[:, 2]), mi.Vector3f(d[:, 0], d[:, 1], d[:, 2]))
    if maxt is not None:
        ray.maxt = mi.Float(np.ascontiguousarray(maxt, np.float32))
    return ray


def ray_test(scene, origins, dirs, maxt=None):
    """Boolean [N]: True if the segment is blocked."""
    mi = init_mitsuba()
    return np.asarray(scene.ray_test(_rays(mi, origins, dirs, maxt)), bool)


def ray_intersect(scene, origins, dirs):
    """Primary hits: (valid [N], t [N], face [N], bary [N,3] in vertex order)."""
    mi = init_mitsuba()
    si = scene.ray_intersect_preliminary(_rays(mi, origins, dirs))
    valid = np.asarray(si.is_valid(), bool)
    t = np.asarray(si.t, np.float64)
    face = np.asarray(si.prim_index, np.int64)
    uv = np.stack([np.asarray(si.prim_uv[0]), np.asarray(si.prim_uv[1])], 1).astype(np.float64)
    bary = np.stack([1 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], 1)
    face = np.where(valid, face, -1)
    return valid, np.where(valid, t, np.inf), face, np.where(valid[:, None], bary, 0)


# ------------------------------------------------------------------------- sampling
def hammersley(n):
    i = np.arange(n, dtype=np.uint64)
    bits = i.copy()
    bits = ((bits << np.uint64(16)) | (bits >> np.uint64(16))) & np.uint64(0xFFFFFFFF)
    bits = ((bits & np.uint64(0x55555555)) << np.uint64(1)) | ((bits & np.uint64(0xAAAAAAAA)) >> np.uint64(1))
    bits = ((bits & np.uint64(0x33333333)) << np.uint64(2)) | ((bits & np.uint64(0xCCCCCCCC)) >> np.uint64(2))
    bits = ((bits & np.uint64(0x0F0F0F0F)) << np.uint64(4)) | ((bits & np.uint64(0xF0F0F0F0)) >> np.uint64(4))
    bits = ((bits & np.uint64(0x00FF00FF)) << np.uint64(8)) | ((bits & np.uint64(0xFF00FF00)) >> np.uint64(8))
    return np.stack([(i.astype(np.float64) + 0.5) / n, bits.astype(np.float64) / 2.0 ** 32], 1)


def onb(n):
    """Duff et al. branchless orthonormal basis: tangent, bitangent for unit n [N,3]."""
    sign = np.where(n[:, 2] >= 0, 1.0, -1.0)
    a = -1.0 / (sign + n[:, 2])
    b = n[:, 0] * n[:, 1] * a
    t = np.stack([1 + sign * n[:, 0] ** 2 * a, sign * b, -sign * n[:, 0]], 1)
    bt = np.stack([b, sign + n[:, 1] ** 2 * a, -n[:, 1]], 1)
    return t, bt


def cosine_directions(normals, n_rays, rng):
    """[N, R, 3] cosine-weighted directions (Hammersley + per-point random shift)."""
    base = hammersley(n_rays)
    shift = rng.random((len(normals), 1, 2))
    u = (base[None] + shift) % 1.0
    r = np.sqrt(u[..., 0]); phi = 2 * np.pi * u[..., 1]
    lx, ly, lz = r * np.cos(phi), r * np.sin(phi), np.sqrt(np.maximum(0, 1 - u[..., 0]))
    t, bt = onb(normals)
    return lx[..., None] * t[:, None] + ly[..., None] * bt[:, None] + lz[..., None] * normals[:, None]


# ------------------------------------------------------------------------- transfer
def compute_transfer(vertices, faces, normals=None, rays_per_vertex=1024, eps_rel=DEFAULT_EPS_REL,
                     seed=0, subset=None, chunk_rays=2 ** 22, occluder=None):
    """Shadowed transfer T [V,9] float32 (with 1/pi), ao [V], analytic unshadowed [V,9],
    and the Monte-Carlo unshadowed estimate (sampling check) for the points `subset`.

    occluder: optional (vertices, faces) to trace against (default: the mesh itself)."""
    if normals is None:
        normals = area_weighted_normals(vertices, faces)
    idx = np.arange(len(vertices)) if subset is None else np.asarray(subset)
    scene = occlusion_scene(*(occluder or (vertices, faces)))
    eps = eps_rel * bbox_diagonal(vertices)
    rng = np.random.default_rng(seed)
    T = np.zeros((len(idx), 9)); T_mc_unshadowed = np.zeros((len(idx), 9)); ao = np.zeros(len(idx))
    step = max(1, chunk_rays // rays_per_vertex)
    for s in range(0, len(idx), step):
        sel = idx[s:s + step]
        n = normals[sel]
        d = cosine_directions(n, rays_per_vertex, rng)                      # [c,R,3]
        o = np.repeat(vertices[sel] + eps * n, rays_per_vertex, 0)
        vis = ~ray_test(scene, o, d.reshape(-1, 3)).reshape(len(sel), rays_per_vertex)
        Y = sh_basis(d)                                                     # [c,R,9]
        T[s:s + len(sel)] = np.einsum('cr,crk->ck', vis, Y) / rays_per_vertex
        T_mc_unshadowed[s:s + len(sel)] = Y.mean(1)
        ao[s:s + len(sel)] = vis.mean(1)
    return dict(T=T.astype(np.float32), ao=ao.astype(np.float32),
                T_unshadowed=unshadowed_transfer(normals[idx]).astype(np.float32),
                T_mc_unshadowed=T_mc_unshadowed.astype(np.float32),
                normals=normals[idx].astype(np.float32), eps=eps, rays=rays_per_vertex, seed=seed)


# --------------------------------------------------------------------------- cameras
def look_at_basis(position, forward):
    forward = forward / np.linalg.norm(forward)
    up_hint = np.array([0.0, 1.0, 0.0])
    if abs(forward @ up_hint) > 0.99:
        up_hint = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, up_hint); right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return right, up, forward


def load_cameras(split, dataset=DATASET):
    meta = json.loads((Path(dataset) / ('transforms_%s.json' % split)).read_text())
    fov_x = float(meta['camera_angle_x'])
    cams = []
    for frame in meta['frames']:
        c2w = np.asarray(frame['transform_matrix'], np.float64)
        right, up, forward = look_at_basis(c2w[:3, 3], -c2w[:3, 2])
        dev = max(np.abs(right - c2w[:3, 0] / np.linalg.norm(c2w[:3, 0])).max(),
                  np.abs(up - c2w[:3, 1] / np.linalg.norm(c2w[:3, 1])).max())
        cams.append(dict(file_path=frame['file_path'], position=c2w[:3, 3], right=right, up=up,
                         forward=forward, tan_x=math.tan(fov_x / 2), tan_y=math.tan(fov_x / 2),
                         c2w_basis_deviation=float(dev)))
    return cams


def camera_rays(cam, res):
    c = (np.arange(res) + 0.5) / res * 2 - 1
    ndc_x = c[None, :].repeat(res, 0)
    ndc_y = -c[:, None].repeat(res, 1)
    d = (cam['forward'][None, None] + ndc_x[..., None] * cam['tan_x'] * cam['right']
         + ndc_y[..., None] * cam['tan_y'] * cam['up'])
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return np.broadcast_to(cam['position'], d.shape).reshape(-1, 3), d.reshape(-1, 3)


def project(points, cam, res):
    """World points -> (row, col) continuous pixel coords (pixel centres at +0.5)."""
    rel = points - cam['position']
    z = rel @ cam['forward']
    ndc_x = (rel @ cam['right']) / z / cam['tan_x']
    ndc_y = (rel @ cam['up']) / z / cam['tan_y']
    return (1 - ndc_y) * res / 2, (ndc_x + 1) * res / 2


# ------------------------------------------------------------------------- presets
def load_preset(path):
    preset = json.loads(Path(path).read_text())
    if 'preset' in preset:  # render_lit's preset.json wraps the dict with render settings
        preset = preset['preset']
    if 'sky_sh' not in preset and not preset.get('lights'):
        raise ValueError('%s has neither sky_sh nor lights' % path)
    lights = []
    for light in preset.get('lights', []):
        kind = light['type']
        if kind == 'directional':
            d = np.asarray(light['direction'], np.float64)
            lights.append(dict(type=kind, direction=d / np.linalg.norm(d),
                               irradiance=np.asarray(light['irradiance'], np.float64)))
        elif kind == 'point':
            lights.append(dict(type=kind, position=np.asarray(light['position'], np.float64),
                               intensity=np.asarray(light['intensity'], np.float64)))
        else:
            raise ValueError('Unknown light type %r' % kind)
    sky = np.asarray(preset.get('sky_sh', np.zeros((9, 3))), np.float64)
    if sky.shape != (9, 3):
        raise ValueError('sky_sh must be [9][3]')
    return dict(sky_sh=sky, lights=lights)


def preset_name(path):
    path = Path(path)
    return path.parent.name if path.name == 'preset.json' else path.stem


def light_directions(lights, positions):
    """Per light: unit direction towards it [..., 3], distance (inf for directional)."""
    out = []
    for light in lights:
        if light['type'] == 'directional':
            w = np.broadcast_to(light['direction'], positions.shape)
            out.append((w, np.full(positions.shape[:-1], np.inf)))
        else:
            v = light['position'] - positions
            d = np.linalg.norm(v, axis=-1)
            out.append((v / np.maximum(d, 1e-20)[..., None], d))
    return out


def light_visibility(vertices, faces, lights, split, res=128, eps_rel=DEFAULT_EPS_REL,
                     dataset=DATASET, normals=None):
    """Primary hits at pixel centres + binary visibility per light for every camera."""
    if normals is None:
        normals = area_weighted_normals(vertices, faces)
    scene = occlusion_scene(vertices, faces)
    cams = load_cameras(split, dataset)
    eps = eps_rel * bbox_diagonal(vertices)
    fn = face_cross(vertices, faces); fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20)
    V = len(cams)
    out = dict(hit=np.zeros((V, res, res), bool), face_id=np.full((V, res, res), -1, np.int32),
               bary=np.zeros((V, res, res, 3), np.float32), position=np.zeros((V, res, res, 3), np.float32),
               normal=np.zeros((V, res, res, 3), np.float32), origin=np.zeros((V, res, res, 3), np.float32),
               visibility=np.zeros((len(lights), V, res, res), bool),
               reprojection_error_px=np.zeros(V, np.float32), c2w_basis_deviation=np.zeros(V, np.float32))
    for v, cam in enumerate(cams):
        o, d = camera_rays(cam, res)
        valid, t, face, bary = ray_intersect(scene, o, d)
        pos = (vertices[faces[np.maximum(face, 0)]] * bary[:, :, None]).sum(1)
        n = (normals[faces[np.maximum(face, 0)]] * bary[:, :, None]).sum(1)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
        ng = fn[np.maximum(face, 0)]
        ng = np.where(((ng * d).sum(1) > 0)[:, None], -ng, ng)
        hits = np.flatnonzero(valid)
        origin = pos[hits] + eps * ng[hits]
        for li, (w, dist) in enumerate(light_directions(lights, origin)):
            maxt = None if lights[li]['type'] == 'directional' else 0.999 * dist
            blocked = ray_test(scene, origin, w, maxt)
            vis = np.zeros(res * res, bool); vis[hits] = ~blocked
            out['visibility'][li, v] = vis.reshape(res, res)
        rows, cols = project(pos[hits], cam, res)
        pr, pc = np.divmod(hits, res)
        out['reprojection_error_px'][v] = float(np.abs(np.stack([rows - pr - 0.5, cols - pc - 0.5])).max()) if len(hits) else 0
        out['c2w_basis_deviation'][v] = cam['c2w_basis_deviation']
        out['hit'][v] = valid.reshape(res, res)
        out['face_id'][v] = face.reshape(res, res)
        out['bary'][v] = bary.reshape(res, res, 3)
        out['position'][v] = np.where(valid[:, None], pos, 0).reshape(res, res, 3)
        out['normal'][v] = np.where(valid[:, None], n, 0).reshape(res, res, 3)
        shadow_origin = np.zeros((res * res, 3)); shadow_origin[hits] = origin  # shadow-ray starts (pos + eps*n_g)
        out['origin'][v] = shadow_origin.reshape(res, res, 3)
    out['names'] = np.array([c['file_path'] for c in cams])
    out['eps'] = eps
    return out


# ---------------------------------------------------------------------------- shade
def subpixel_geometry(vertices, faces, split, res, ss, dataset=DATASET, normals=None, interreflect=False,
                      eps_rel=DEFAULT_EPS_REL):
    """Sub-pixel rays for supersampled principled shading (fixed mesh and cameras: built once).

    Per camera and res x res pixel, S = ss*ss rays on a regular sub-grid (row-major, same pixel order as
    light_visibility): unit shading normal (two-sided: flipped with a back-facing geometric normal) and the
    direction towards the camera, [V, res*res, S, 3] float16; weight [V, res*res, S] float16 = 1/S where the
    sub-ray hits, else 0 (coverage-weighted sum = area average of premultiplied radiance). interreflect: the
    mirror direction of each hit is traced against the mesh; blocked [V, res*res, S] bool and, at that
    hit, normal2 (facing the incoming ray) and view2 (back along it)."""
    if normals is None:
        normals = area_weighted_normals(vertices, faces)
    scene = occlusion_scene(vertices, faces)
    cams = load_cameras(split, dataset)
    eps = eps_rel * bbox_diagonal(vertices)
    fn = face_cross(vertices, faces); fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20)
    V, P, S, big = len(cams), res * res, ss * ss, res * ss
    order = np.arange(big * big).reshape(res, ss, res, ss).transpose(0, 2, 1, 3).reshape(P, S)
    out = dict(normal=np.zeros((V, P, S, 3), np.float16), view=np.zeros((V, P, S, 3), np.float16),
               weight=np.zeros((V, P, S), np.float16))
    if interreflect:
        out.update(blocked=np.zeros((V, P, S), bool), normal2=np.zeros((V, P, S, 3), np.float16),
                   view2=np.zeros((V, P, S, 3), np.float16))
    for v, cam in enumerate(cams):
        o, d = camera_rays(cam, big)
        valid, t, face, bary = ray_intersect(scene, o, d)
        hits = np.flatnonzero(valid)
        dh = d[hits]
        ng = fn[face[hits]]
        back = (ng * dh).sum(1) > 0
        ng = np.where(back[:, None], -ng, ng)
        n = (normals[faces[face[hits]]] * bary[hits][:, :, None]).sum(1)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
        n = np.where(back[:, None], -n, n)
        normal = np.zeros((big * big, 3)); normal[hits] = n
        out['normal'][v] = normal[order]
        out['view'][v] = (-d)[order]
        out['weight'][v] = (valid / S)[order]
        if interreflect:
            pos = (vertices[faces[face[hits]]] * bary[hits][:, :, None]).sum(1)
            refl = dh - 2 * (n * dh).sum(1, keepdims=True) * n
            refl /= np.maximum(np.linalg.norm(refl, axis=1, keepdims=True), 1e-20)
            v2, _, f2, b2 = ray_intersect(scene, pos + eps * ng, refl)
            blocked = np.zeros(big * big, bool); blocked[hits] = v2
            n2 = (normals[faces[np.maximum(f2, 0)]] * b2[:, :, None]).sum(1)
            n2 /= np.maximum(np.linalg.norm(n2, axis=1, keepdims=True), 1e-20)
            n2 = np.where(((n2 * refl).sum(1) > 0)[:, None], -n2, n2)
            normal2 = np.zeros((big * big, 3)); normal2[hits] = np.where(v2[:, None], n2, n)
            view2 = np.zeros((big * big, 3)); view2[hits] = -refl
            out['blocked'][v] = blocked[order]
            out['normal2'][v] = normal2[order]
            out['view2'][v] = view2[order]
    return out


def shade(albedo, T_interp, normals, positions, sky_sh, lights, visibility):
    """Lambertian relighting, exactly the sh.py contract. numpy or torch, any [...] shape.

    albedo [...,3]; T_interp [...,9] (shadowed transfer incl. 1/pi, interpolated);
    normals [...,3] (unit); positions [...,3] raw space; sky_sh [9,3]; lights: list of
    dicts (load_preset format or raw preset JSON entries); visibility [L,...] (0/1).
    Returns rgb [...,3] (linear)."""
    torch_mode = hasattr(albedo, 'new_tensor')
    if torch_mode:
        import torch
        arr = lambda x: albedo.new_tensor(np.asarray(x, np.float64))  # noqa: E731
        norm = lambda x: torch.linalg.norm(x, dim=-1, keepdim=True)  # noqa: E731
        clamp0 = lambda x: torch.clamp(x, min=0)  # noqa: E731
    else:
        arr = lambda x: np.asarray(x, np.float64)  # noqa: E731
        norm = lambda x: np.linalg.norm(x, axis=-1, keepdims=True)  # noqa: E731
        clamp0 = lambda x: np.maximum(x, 0)  # noqa: E731
    radiance = T_interp @ arr(sky_sh)
    for li, light in enumerate(lights):
        if light['type'] == 'directional':
            w = arr(light['direction']); w = w / norm(w)
            E = arr(light['irradiance'])
            cos = clamp0((normals * w).sum(-1, keepdims=True))
            contrib = cos * E
        else:
            v = arr(light['position']) - positions
            d = norm(v)
            cos = clamp0((normals * v).sum(-1, keepdims=True) / d)
            contrib = cos * arr(light['intensity']) / d ** 2
        radiance = radiance + visibility[li][..., None] * contrib / math.pi
    return albedo * radiance


def interpolate(values, faces, face_id, bary):
    """Per-vertex values [V,C] -> per-pixel [..., C] using face ids / barycentrics."""
    f = faces[np.maximum(face_id, 0)]
    out = (values[f] * bary[..., None]).sum(-2)
    return np.where((face_id >= 0)[..., None], out, 0)


# ---------------------------------------------------------------------- verification
def icosphere(subdivisions=4, radius=0.5):
    import trimesh
    s = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
    return np.asarray(s.vertices, np.float64), np.asarray(s.faces, np.int64)


def example_preset():
    """Temporary test preset (raw render space): sun from above-side, one point light,
    and a mildly directional sky."""
    sky = np.zeros((9, 3))
    sky[0] = np.array([0.35, 0.40, 0.50]) / C0           # constant term
    sky[1] = np.array([0.15, 0.18, 0.25]) / 0.4886025119029199  # brighter towards +y
    return {'sky_sh': sky.tolist(),
            'lights': [{'type': 'directional', 'direction': [0.6, 0.7, 0.4], 'irradiance': [3.0, 2.7, 2.3]},
                       {'type': 'point', 'position': [-1.2, 0.9, 1.5], 'intensity': [2.0, 2.2, 3.0]}]}


def psnr(a, b, peak=None):
    mse = float(np.mean((a - b) ** 2))
    peak = float(max(np.abs(a).max(), np.abs(b).max())) if peak is None else peak
    return 10 * math.log10(peak ** 2 / max(mse, 1e-30))


def mitsuba_direct(vertices, faces, normals, preset, cam, res, albedo=0.5):
    """Mitsuba path tracer (max_depth=2) at our pixel-centre rays, sky radiance zero.

    Each light is rendered in its own scene and the results summed: with a single delta
    emitter the estimate is deterministic (Mitsuba otherwise picks one emitter per
    sample, which needs many spp)."""
    mi = init_mitsuba()
    bsdf = mi.load_dict({'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': [albedo] * 3}})
    o, d = camera_rays(cam, res)
    total = np.zeros((res * res, 3))
    for light in preset['lights']:
        if light['type'] == 'directional':
            # Mitsuba's direction is the propagation direction (from the light).
            emitter = {'type': 'directional', 'direction': (-light['direction']).tolist(),
                       'irradiance': {'type': 'rgb', 'value': light['irradiance'].tolist()}}
        else:
            emitter = {'type': 'point', 'position': light['position'].tolist(),
                       'intensity': {'type': 'rgb', 'value': light['intensity'].tolist()}}
        scene = mi.load_dict({'type': 'scene', 'mesh': mitsuba_mesh(mi, vertices, faces, normals, bsdf=bsdf),
                              'integrator': {'type': 'path', 'max_depth': 2}, 'light': emitter})
        sampler = mi.load_dict({'type': 'independent'})
        sampler.seed(0, len(o))
        rgb, _, _ = scene.integrator().sample(scene, sampler, _rays(mi, o, d))
        total += np.stack([np.asarray(rgb[k]) for k in range(3)], 1)
    return total.reshape(res, res, 3)


def mc_sky(vertices, faces, points, normals, sky_sh, n_rays=4096, eps_rel=DEFAULT_EPS_REL, seed=123):
    """Independent MC reference of (1/pi) int V cos L_sky dw (uniform hemisphere sampling)."""
    scene = occlusion_scene(vertices, faces)
    eps = eps_rel * bbox_diagonal(vertices)
    rng = np.random.default_rng(seed)
    out = np.zeros((len(points), 3))
    step = max(1, 2 ** 22 // n_rays)
    for s in range(0, len(points), step):
        n = normals[s:s + step]
        u = rng.random((len(n), n_rays, 2))
        z = u[..., 0]; r = np.sqrt(np.maximum(0, 1 - z * z)); phi = 2 * np.pi * u[..., 1]
        t, bt = onb(n)
        d = (r * np.cos(phi))[..., None] * t[:, None] + (r * np.sin(phi))[..., None] * bt[:, None] + z[..., None] * n[:, None]
        o = np.repeat(points[s:s + step] + eps * n, n_rays, 0)
        vis = ~ray_test(scene, o, d.reshape(-1, 3)).reshape(len(n), n_rays)
        L = sh_basis(d) @ sky_sh                                   # [c,R,3]
        # pdf = 1/(2pi): (1/pi) * mean(V cos L) * 2pi
        out[s:s + step] = 2 * np.einsum('cr,crk->ck', vis * z, L) / n_rays
    return out


def verify(preset_path=None, out_dir=OUT, rays=1024):
    report = {}
    # (a) convex sphere: shadowed == unshadowed
    sv, sf = icosphere(4)
    t0 = time.time()
    sp = compute_transfer(sv, sf, rays_per_vertex=rays, seed=1)
    report['sphere'] = dict(vertices=len(sv), seconds=time.time() - t0,
                            max_abs_T_minus_Tunshadowed_mc=float(np.abs(sp['T'] - sp['T_mc_unshadowed']).max()),
                            max_abs_T_minus_Tunshadowed_analytic=float(np.abs(sp['T'] - sp['T_unshadowed']).max()),
                            rms_T_minus_Tunshadowed_analytic=float(np.sqrt(np.mean((sp['T'] - sp['T_unshadowed']) ** 2))),
                            ao_min=float(sp['ao'].min()))
    print('sphere', report['sphere'], flush=True)

    # (b,c) teapot
    vertices, faces = load_mesh()
    normals = area_weighted_normals(vertices, faces)
    t0 = time.time()
    tr = compute_transfer(vertices, faces, normals, rays_per_vertex=rays, seed=0)
    t1 = time.time() - t0
    rng = np.random.default_rng(7)
    subset = np.sort(rng.choice(len(vertices), 2000, replace=False))
    tr4 = compute_transfer(vertices, faces, normals, rays_per_vertex=4096, seed=11, subset=subset)
    tr4b = compute_transfer(vertices, faces, normals, rays_per_vertex=4096, seed=12, subset=subset)
    diff = tr['T'][subset] - tr4['T']
    diff44 = tr4b['T'] - tr4['T']
    report['teapot'] = dict(
        vertices=len(vertices), rays=rays, seconds=t1,
        dc_shadowed_le_unshadowed=bool((tr['T'][:, 0] <= tr['T_unshadowed'][:, 0] + 1e-6).all()),
        ao_min=float(tr['ao'].min()), ao_max=float(tr['ao'].max()), ao_mean=float(tr['ao'].mean()),
        ao_fraction_below_0_9=float((tr['ao'] < 0.9).mean()),
        mc_unshadowed_vs_analytic_max=float(np.abs(tr['T_mc_unshadowed'] - tr['T_unshadowed']).max()),
        conv_1024_vs_4096_rms=float(np.sqrt(np.mean(diff ** 2))),
        conv_1024_vs_4096_max=float(np.abs(diff).max()),
        conv_4096_vs_4096_rms=float(np.sqrt(np.mean(diff44 ** 2))),
        conv_ao_1024_vs_4096_rms=float(np.sqrt(np.mean((tr['ao'][subset] - tr4['ao']) ** 2))),
        conv_ao_1024_vs_4096_max=float(np.abs(tr['ao'][subset] - tr4['ao']).max()),
        T_dc_rms=float(np.sqrt(np.mean(tr['T'][:, 0] ** 2))))
    print('teapot', report['teapot'], flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    _ao_png(vertices, tr['ao'], out_dir / 'ao_vertices.png')

    # (3) visibility alignment on the test split
    preset = load_preset(preset_path) if preset_path else _as_loaded(example_preset())
    vis = light_visibility(vertices, faces, preset['lights'], 'test', 128, normals=normals)
    from PIL import Image
    ious, dis, ious50 = [], [], []
    for v, name in enumerate(vis['names']):
        img = Image.open(DATASET / (str(name) + '.png')).convert('RGBA')
        alpha = np.asarray(img.resize((128, 128), Image.BOX), np.float32)[..., 3] / 255
        a99, a50, hit = alpha >= 0.99, alpha >= 0.5, vis['hit'][v]
        ious.append((a99 & hit).sum() / max((a99 | hit).sum(), 1))
        ious50.append((a50 & hit).sum() / max((a50 | hit).sum(), 1))
        dis.append((a50 != hit).mean())
    report['visibility_test'] = dict(
        views=len(vis['names']), iou_alpha099_mean=float(np.mean(ious)), iou_alpha05_mean=float(np.mean(ious50)),
        iou_alpha05_min=float(np.min(ious50)), pixel_disagreement_alpha05_mean=float(np.mean(dis)),
        reprojection_error_px_max=float(vis['reprojection_error_px'].max()),
        c2w_basis_deviation_max=float(vis['c2w_basis_deviation'].max()),
        lit_fraction_of_hits=[float(vis['visibility'][i][vis['hit']].mean()) for i in range(len(preset['lights']))])
    try:
        report['nvdiffrast'] = compare_nvdiffrast(vertices, faces, vis, 'test', 128)
    except Exception as exc:  # optional dependency path
        report['nvdiffrast'] = 'skipped: %r' % (exc,)
    print('visibility', report['visibility_test'], report['nvdiffrast'], flush=True)

    # (5) shade() vs Mitsuba (direct lights) and vs MC (sky)
    cams = load_cameras('test')
    psnrs, maxerr = [], []
    images = []
    for v in (0, len(cams) // 2):
        hit = vis['hit'][v]
        ref = mitsuba_direct(vertices, faces, normals, preset, cams[v], 128)
        Ti = interpolate(tr['T'].astype(np.float64), faces, vis['face_id'][v], vis['bary'][v].astype(np.float64))
        ours = shade(np.full((128, 128, 3), 0.5), Ti, vis['normal'][v].astype(np.float64),
                     vis['position'][v].astype(np.float64), np.zeros((9, 3)), preset['lights'], vis['visibility'][:, v])
        ours[~hit] = 0
        psnrs.append(psnr(ours, ref))
        err = np.abs(ours - ref).max(-1)
        maxerr.append(float((err > 0.05 * ref.max()).mean()))
        images.append((ref, ours))
    report['shade_vs_mitsuba_direct'] = dict(views=[0, len(cams) // 2], psnr=psnrs,
                                             frac_pixels_err_gt_5pct=maxerr)
    _compare_png(images, out_dir / 'shade_vs_mitsuba.png')
    # sky: at vertices (independent MC, uniform sampling) and at pixels (+ interpolation)
    sky = preset['sky_sh']
    sub = subset[:500]
    ref_v = mc_sky(vertices, faces, vertices[sub], normals[sub], sky)
    ours_v = tr['T'][sub].astype(np.float64) @ sky
    v = 0; hit = vis['hit'][v]
    pix = np.flatnonzero(hit.ravel())[::8]
    pos = vis['position'][v].reshape(-1, 3)[pix].astype(np.float64)
    nrm = vis['normal'][v].reshape(-1, 3)[pix].astype(np.float64)
    ref_p = mc_sky(vertices, faces, pos, nrm, sky)
    Ti = interpolate(tr['T'].astype(np.float64), faces, vis['face_id'][v].ravel()[pix],
                     vis['bary'][v].reshape(-1, 3)[pix].astype(np.float64))
    ours_p = Ti @ sky
    report['sky_vs_mc'] = dict(vertex_rel_rms=float(np.sqrt(np.mean((ours_v - ref_v) ** 2)) / np.mean(ref_v)),
                               vertex_psnr=psnr(ours_v, ref_v),
                               pixel_rel_rms=float(np.sqrt(np.mean((ours_p - ref_p) ** 2)) / np.mean(ref_p)),
                               pixel_psnr=psnr(ours_p, ref_p), pixels=len(pix))
    print('shade', report['shade_vs_mitsuba_direct'], report['sky_vs_mc'], flush=True)
    (out_dir / 'verify.json').write_text(json.dumps(report, indent=1))
    return report


def _as_loaded(preset):
    import tempfile
    with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f:
        json.dump(preset, f)
    return load_preset(f.name)


def compare_nvdiffrast(vertices, faces, vis, split, res):
    """Rasterise the HKTex-normalised mesh with nvdiffrast exactly as CudaMeshRaster does
    (re-implemented here, read-only) and compare face ids with our ray-cast hits."""
    import torch
    import trimesh
    import nvdiffrast.torch as dr
    tm = trimesh.Trimesh(vertices, faces, process=False)
    t, s = -np.asarray(tm.centroid), 2.0 / float(max(tm.extents))
    vn = torch.tensor((vertices + t) * s, dtype=torch.float32, device='cuda')
    fc = torch.tensor(faces, dtype=torch.int32, device='cuda')
    ctx = dr.RasterizeCudaContext()
    agree, hit_dis, dist, shared = [], [], [], []
    for v, cam in enumerate(load_cameras(split)):
        origin = (cam['position'] + t) * s
        R = torch.tensor(np.stack([cam['right'], cam['up'], cam['forward']], 1), dtype=torch.float32, device='cuda')
        rel = vn - torch.tensor(origin, dtype=torch.float32, device='cuda')
        xyz = rel[:, 0, None] * R[0] + rel[:, 1, None] * R[1] + rel[:, 2, None] * R[2]
        clip = torch.stack((xyz[:, 0] / cam['tan_x'], xyz[:, 1] / cam['tan_y'], xyz[:, 2] - .02, xyz[:, 2]), 1)
        rast, _ = dr.rasterize(ctx, clip[None].contiguous(), fc, resolution=[res, res])
        ids = (rast[0].flip(0)[..., 3].long() - 1).cpu().numpy()
        ours = vis['face_id'][v]
        both = (ids >= 0) & (ours >= 0)
        agree.append((ids[both] == ours[both]).mean())
        hit_dis.append(((ids >= 0) != (ours >= 0)).mean())
        # Where ids differ: distance between the two surface points (raw units), and
        # whether the two faces share a vertex (an edge tie of sub-pixel triangles).
        uv = rast[0].flip(0)[..., :2].cpu().numpy().astype(np.float64)
        b = np.stack([uv[..., 0], uv[..., 1], 1 - uv[..., 0] - uv[..., 1]], -1)
        p_nv = (vertices[faces[np.maximum(ids, 0)]] * b[..., None]).sum(-2)
        dist.append(np.linalg.norm(p_nv - vis['position'][v], axis=-1)[both])
        diff = both & (ids != ours)
        fa, fb = faces[ids[diff]], faces[ours[diff]]
        shared.append((fa[:, :, None] == fb[:, None, :]).any((1, 2)))
    dist, shared = np.concatenate(dist), np.concatenate(shared)
    return dict(hit_point_distance_median=float(np.median(dist)), hit_point_distance_p99=float(np.percentile(dist, 99)),
                differing_ids_sharing_a_vertex=float(shared.mean()) if len(shared) else 1.0,
                mesh_bbox_diagonal=bbox_diagonal(vertices),
                face_id_agreement_mean=float(np.mean(agree)), face_id_agreement_min=float(np.min(agree)),
                hit_mask_disagreement_mean=float(np.mean(hit_dis)), hit_mask_disagreement_max=float(np.max(hit_dis)))


def _ao_png(vertices, ao, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (a, b, name) in zip(axes, [(0, 1, 'front (x,y)'), (2, 1, 'side (z,y)'), (0, 2, 'top (x,z)')]):
        depth = vertices[:, 3 - a - b]
        order = np.argsort(depth)
        sc = ax.scatter(vertices[order, a], vertices[order, b], c=ao[order], s=3, cmap='gray', vmin=0, vmax=1)
        ax.set_aspect('equal'); ax.set_title('AO, ' + name)
    fig.colorbar(sc, ax=axes, shrink=0.8)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _compare_png(images, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(images), 3, figsize=(12, 4 * len(images)), squeeze=False)
    for row, (ref, ours) in zip(axes, images):
        peak = max(ref.max(), 1e-6)
        row[0].imshow(np.clip(ref / peak, 0, 1)); row[0].set_title('Mitsuba path max_depth=2')
        row[1].imshow(np.clip(ours / peak, 0, 1)); row[1].set_title('prt.shade (direct lights)')
        im = row[2].imshow(np.abs(ours - ref).max(-1) / peak, cmap='magma', vmin=0, vmax=0.2)
        row[2].set_title('|diff| / peak'); fig.colorbar(im, ax=row[2])
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ------------------------------------------------------------------------------ CLI
def write_transfer(rays, eps_rel, seed, out_dir=OUT):
    vertices, faces = load_mesh()
    normals = area_weighted_normals(vertices, faces)
    t0 = time.time()
    tr = compute_transfer(vertices, faces, normals, rays_per_vertex=rays, eps_rel=eps_rel, seed=seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / 'transfer.npz', T=tr['T'], T_unshadowed=tr['T_unshadowed'], ao=tr['ao'],
                        normals=normals.astype(np.float32), vertices=vertices.astype(np.float32),
                        faces=faces.astype(np.int32), rays=rays, seed=seed, eps=tr['eps'], eps_rel=eps_rel,
                        mesh=str(MESH.relative_to(ROOT)), normals_kind='area_weighted',
                        sampling='cosine-weighted Hammersley + per-vertex Cranley-Patterson shift')
    print('transfer.npz: %d vertices x %d rays in %.1fs' % (len(vertices), rays, time.time() - t0))


def write_visibility(preset_path, splits, res, eps_rel, out_dir=OUT):
    vertices, faces = load_mesh()
    normals = area_weighted_normals(vertices, faces)
    preset = load_preset(preset_path)
    name = preset_name(preset_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in splits:
        t0 = time.time()
        vis = light_visibility(vertices, faces, preset['lights'], split, res, eps_rel, normals=normals)
        path = out_dir / ('visibility_%s_%s_%d.npz' % (name, split, res))
        np.savez_compressed(path, visibility=vis['visibility'].astype(np.uint8), hit=vis['hit'],
                            face_id=vis['face_id'], bary=vis['bary'], position=vis['position'],
                            normal=vis['normal'], names=vis['names'], eps=vis['eps'],
                            lights=json.dumps([{k: (v.tolist() if hasattr(v, 'tolist') else v)
                                                for k, v in light.items()} for light in preset['lights']]),
                            preset=str(preset_path), resolution=res,
                            reprojection_error_px=vis['reprojection_error_px'])
        print('%s: %d views, %d lights, %.1fs, lit fractions %s' % (
            path.name, len(vis['names']), len(preset['lights']), time.time() - t0,
            [round(float(vis['visibility'][i][vis['hit']].mean()), 3) for i in range(len(preset['lights']))]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('command', choices=('transfer', 'visibility', 'verify', 'all', 'example-preset'))
    p.add_argument('--preset', type=Path, action='append', default=[])
    p.add_argument('--splits', nargs='+', default=['train', 'test'])
    p.add_argument('--resolution', type=int, default=128)
    p.add_argument('--rays', type=int, default=1024)
    p.add_argument('--eps-rel', type=float, default=DEFAULT_EPS_REL)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--variant', default=None, help='mitsuba variant (default cuda_ad_rgb, then llvm)')
    a = p.parse_args(argv)
    if a.command == 'example-preset':
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / 'example_preset.json').write_text(json.dumps(example_preset(), indent=1))
        print(a.out / 'example_preset.json')
        return
    init_mitsuba(a.variant)
    if a.command in ('transfer', 'all'):
        write_transfer(a.rays, a.eps_rel, a.seed, a.out)
    if a.command in ('visibility', 'all'):
        if not a.preset:
            p.error('--preset is required')
        for preset in a.preset:
            write_visibility(preset, a.splits, a.resolution, a.eps_rel, a.out)
    if a.command == 'verify':
        verify(a.preset[0] if a.preset else None, a.out, a.rays)


if __name__ == '__main__':
    main()
