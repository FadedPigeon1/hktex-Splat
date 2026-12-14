"""Lighting presets and a lit multi-view dataset of the GT teapot (Mitsuba, direct light only).

Every preset is exactly representable in the lighting contract of
splatting_script/relighting/sh.py: an order-2 SH sky ([9][3] linear RGB) plus
directional / point lights, Lambertian shading, E/pi convention. Skies are built
as sums of non-negative degree-<=2 polynomial lobes  c * ((1 + w.d)/2)^p  (p in
{0, 1, 2}), which order-2 SH represents exactly, so the sky radiance is
non-negative over the whole sphere by construction (also checked numerically).

Mitsuba conventions (verified by `check`, see experiments/teapot_lit/convention_check.json):
* envmap (identity to_world): bitmap pixel (row j, col i) of an H x W image is the
  radiance arriving from world direction
      theta = pi j/(H - 1),  phi = 2 pi ((i + 0.5)/W - 0.5),
      d = (-sin(theta) sin(phi), cos(theta), sin(theta) cos(phi))
  i.e. +y is up (row 0 is the +y pole, row H-1 the -y pole: rows are vertex-centred,
  columns texel-centred), u = 0.5 looks towards +z, u = 0.75 towards -x.
* directional emitter: `direction` is the direction light travels (= -w_l),
  `irradiance` = E_l.   point emitter: `intensity` = I_l (E = I/d^2).
* Two-sided diffuse BSDF, path integrator max_depth=2 (emitter sampling + BSDF
  sampling with MIS, no interreflection), hide_emitters -> alpha = coverage and
  the stored RGB is premultiplied (background radiance 0).

Subcommands (run on a GPU node, variant cuda_ad_rgb):
  check      verify the envmap / directional / point conventions on a unit sphere
  calibrate  render a few low-res views per preset and print exposure multipliers
  render     render the lit dataset (+ albedo AOV ground truth, summary, preview)
  presets    print the preset definitions as JSON (no Mitsuba, runs anywhere)

Example:
  python -m splatting_script.relighting.render_lit check
  python -m splatting_script.relighting.render_lit render --presets day sunset night
  python -m splatting_script.relighting.render_lit render --max-views 2 --resolution 128 \
      --spp 16 --out experiments/teapot_lit/_smoke          # smoke test

Outputs per preset (<out>/<preset>/): transforms_{train,test}.json (camera data copied
from experiments/teapot_multiview), {train,test}/r_XXX.png (RGBA sRGB, for viewing),
rgb_linear_{split}.npy [V,H,W,3] float16 (linear, premultiplied by coverage),
alpha_{split}.npy [V,H,W] float16, the same at 128x128 (area/box downsampled)
rgb_linear_128_{split}.npy / alpha_128_{split}.npy, and preset.json.
<out>/albedo/: albedo_128_test.npy (linear, premultiplied), alpha_128_test.npy, PNGs.

Glossy datasets (--material principled): the object BSDF becomes
  twosided(principled(base_color = GT albedo texture, roughness, metallic, specular))
(the HKTex authors' material, constant scalars), and the extra outputs per preset are
  diffuse_lobe_128_{split}.npy   render of the SAME scene with metallic=0, specular=0
                                 (pure Disney-diffuse lobe of `principled`)
  diffuse_linear_128_{split}.npy (1 - metallic) * diffuse_lobe (the diffuse part of the image)
  specular_linear_128_{split}.npy rgb_linear_128 - diffuse_linear_128 (specular/metallic part,
                                 incl. every path with a specular bounce; MC noise, can be < 0)
  diffuse_shading_128_{split}.npy diffuse_lobe / albedo (fg pixels, 0 elsewhere)
plus <out>/geometry/ (per-pixel GT normals / positions / view dirs) and material.json.
  python -m splatting_script.relighting.render_lit render --material principled \
      --roughness 0.3 --metallic 0.0 --specular 0.5 --max-depth 3 --out experiments/teapot_lit_glossy

Asset (real glTF material) datasets (--material asset): the object BSDF is the GLB's own
material, read from --asset-glb (data/ai_test_-_teapot_with_reflective_surface.glb, identical to
data/teapot/prepared/teapot.glb):
  twosided(normalmap(principled(base_color = baseColorTexture (sRGB), roughness = G channel of
  metallicRoughnessTexture (linear), metallic = B channel (linear), specular = --asset-specular)))
(--normal-map off drops the normalmap wrapper). glTF tangent frame (TANGENT attribute, w = +1
everywhere, T ~ dp/du, B = N x T) equals Mitsuba's normalmap frame (s = Gram-Schmidt(dp_du),
t = n x s), so the glTF (OpenGL, +Y) normal texture is used as is, no green flip.
Extra outputs: <out>/material/roughness_128_{split}.npy, metallic_128_{split}.npy (GT texture
values seen per pixel, premultiplied by coverage like albedo/), albedo/ (= base colour), geometry/,
material.json. The diffuse-lobe outputs are only rendered when the metallic texture is < 1
somewhere (the teapot's is exactly 1: diffuse weight (1 - metallic) = 0, image = specular only).
Preset 'studio' (asset mode) is an equirect envmap of rectangular softboxes (studio_envmap),
saved as <out>/studio/envmap.npy / envmap.exr in the Mitsuba envmap convention above.
  python -m splatting_script.relighting.render_lit render --material asset --normal-map on \
      --max-depth 6 --presets day sunset night overcast golden_hour studio --out experiments/teapot_lit_chrome
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from splatting_script.relighting.sh import sh_basis, unshadowed_transfer

REPO = Path(__file__).resolve().parents[2]
MULTIVIEW = REPO/'experiments'/'teapot_multiview'
DEFAULT_OUT = REPO/'experiments'/'teapot_lit'
DEFAULT_MESH = REPO/'data'/'teapot'/'prepared'/'teapot.glb'
ENV_HEIGHT = 256          # envmap bitmap is (ENV_HEIGHT, 2*ENV_HEIGHT)
ASSET_GLB = REPO/'data'/'ai_test_-_teapot_with_reflective_surface.glb'

# ----------------------------------------------------------------------------- SH sky

def _quadrature(n_theta=24, n_phi=48):
    """Gauss-Legendre in cos(theta) x uniform phi: exact for the SH products used here."""
    x, w = np.polynomial.legendre.leggauss(n_theta)
    phi = (np.arange(n_phi) + 0.5)*2*math.pi/n_phi
    ct, ph = np.meshgrid(x, phi, indexing='ij')
    st = np.sqrt(1 - ct**2)
    d = np.stack((st*np.cos(ph), ct, st*np.sin(ph)), -1).reshape(-1, 3)
    weights = (w[:, None]*np.full(n_phi, 2*math.pi/n_phi)[None]).reshape(-1)
    return d, weights


def project_sh(fn):
    """Project a function of direction ([N,3] -> [N] or [N,C]) onto order-2 SH."""
    d, wq = _quadrature()
    vals = fn(d)
    return np.einsum('nk,n,n...->k...', sh_basis(d), wq, vals)


def unit(v):
    v = np.asarray(v, float)
    return v/np.linalg.norm(v)


def sun_direction(elevation_deg, azimuth_deg):
    """Towards the sun; azimuth measured from +z towards +x, +y up."""
    el, az = math.radians(elevation_deg), math.radians(azimuth_deg)
    return np.array([math.cos(el)*math.sin(az), math.sin(el), math.cos(el)*math.cos(az)])


def sky_sh_from_lobes(lobes):
    """lobes: list of (rgb, direction, power) -> [9,3] SH of sum rgb*((1+w.d)/2)^power."""
    def fn(d):
        out = np.zeros((len(d), 3))
        for rgb, axis, power in lobes:
            out += np.asarray(rgb, float)[None]*(((1 + d @ unit(axis))/2)**power)[:, None]
        return out
    return project_sh(fn)


def sky_min_radiance(sky_sh, n=512):
    """Minimum per-channel radiance on a dense lat-long grid of n x 2n directions."""
    return env_radiance(np.asarray(sky_sh), n).reshape(-1, 3).min(0)

# ----------------------------------------------------------------------------- presets

UP, DOWN = (0, 1, 0), (0, -1, 0)
LAMP_A = [0.95, 0.75, 1.05]     # outside the GT bounds (|x|<0.54, |y|<0.69, |z|<0.84)
LAMP_B = [-0.95, 0.20, -1.15]

# Exposure multipliers found with `calibrate` (99th percentile of max-RGB over
# foreground pixels ~0.9).  They scale the whole preset (sky and lights alike).
EXPOSURE = {'day': 0.979, 'sunset': 0.99, 'night': 1.358, 'overcast': 1.287, 'golden_hour': 0.943}


def _base_presets():
    day_sun = sun_direction(60, 35)
    sunset_sun = sun_direction(8, -60)
    golden_sun = sun_direction(20, 120)
    return {
        'day': dict(
            description='clear midday: bright blue sky, strong white-yellow sun high up',
            sky=[((0.05, 0.07, 0.10), UP, 0),           # ambient
                 ((0.08, 0.15, 0.32), UP, 1),           # blue sky, brighter towards the zenith
                 ((0.12, 0.11, 0.08), day_sun, 2),      # circumsolar glow
                 ((0.06, 0.05, 0.04), DOWN, 2)],        # ground bounce
            lights=[dict(type='directional', direction=day_sun, irradiance=(3.0, 2.85, 2.5))]),
        'sunset': dict(
            description='sunset: low warm orange sun, darker purple-orange sky',
            sky=[((0.06, 0.035, 0.09), UP, 0),
                 ((0.07, 0.06, 0.17), UP, 1),           # purple-blue zenith
                 ((0.42, 0.17, 0.05), sunset_sun, 2),   # orange glow around the sun
                 ((0.03, 0.02, 0.02), DOWN, 2)],
            lights=[dict(type='directional', direction=sunset_sun, irradiance=(2.6, 1.15, 0.38))]),
        'night': dict(
            description='night: dim deep-blue sky, two warm point lamps near the teapot',
            sky=[((0.016, 0.028, 0.075), UP, 0),
                 ((0.028, 0.055, 0.170), UP, 1)],        # moonlit blue, brighter above
            lights=[dict(type='point', position=LAMP_A, intensity=(4.0, 2.5, 1.1)),
                    dict(type='point', position=LAMP_B, intensity=(2.2, 1.2, 0.45))]),
        'overcast': dict(
            description='overcast: grey sky, brighter at the zenith (CIE-like), no sun',
            sky=[((0.30, 0.31, 0.33), UP, 0),
                 ((0.55, 0.57, 0.60), UP, 1),
                 ((0.04, 0.04, 0.04), DOWN, 2)],
            lights=[]),
        'golden_hour': dict(
            description='golden hour: warm sun ~20 deg up, soft blue sky',
            sky=[((0.07, 0.08, 0.11), UP, 0),
                 ((0.10, 0.17, 0.38), UP, 1),
                 ((0.26, 0.17, 0.08), golden_sun, 2),
                 ((0.05, 0.04, 0.03), DOWN, 2)],
            lights=[dict(type='directional', direction=golden_sun, irradiance=(2.7, 1.95, 1.10))]),
    }


def build_preset(name, exposure=None):
    """JSON-serialisable preset dict in the sh.py contract (exposure already applied)."""
    base = _base_presets()[name]
    k = EXPOSURE[name] if exposure is None else exposure
    sky = sky_sh_from_lobes(base['sky'])*k
    lights = []
    for l in base['lights']:
        if l['type'] == 'directional':
            lights.append(dict(type='directional', direction=unit(l['direction']).tolist(),
                               irradiance=(np.asarray(l['irradiance'])*k).tolist()))
        else:
            lights.append(dict(type='point', position=list(map(float, l['position'])),
                               intensity=(np.asarray(l['intensity'])*k).tolist()))
    return dict(name=name, description=base['description'], exposure=k,
                sky_sh=sky.tolist(), lights=lights,
                sky_lobes=[dict(rgb=list(c), direction=unit(d).tolist(), power=p) for c, d, p in base['sky']],
                sky_lobe_note='sky radiance = exposure * sum rgb*((1+w.direction)/2)^power; sky_sh is its exact SH')

# ----------------------------------------------------------------------------- studio envmap

# Softboxes: (name, rgb radiance, centre elevation deg, centre azimuth deg (sun_direction
# convention: from +z towards +x, +y up), angular width deg, angular height deg, roll deg).
# Each is a planar rectangle seen from the origin: |d.r/d.c| < tan(w/2), |d.u/d.c| < tan(h/2).
STUDIO_SOFTBOXES = [
    ('key_overhead', (1.00, 0.98, 0.95), 55.0, 25.0, 50.0, 30.0, 0.0),
    ('strip_left', (1.20, 1.20, 1.20), 10.0, -80.0, 12.0, 60.0, 0.0),
    ('strip_back_right', (0.90, 0.93, 1.00), 15.0, 145.0, 10.0, 50.0, 0.0),
    ('fill_low_front', (0.30, 0.30, 0.30), -25.0, 10.0, 60.0, 15.0, 0.0),
    ('kicker_top_back', (0.70, 0.70, 0.70), 70.0, 200.0, 25.0, 25.0, 30.0),
]
STUDIO_BACKGROUND = dict(top=(0.015, 0.015, 0.016), horizon=(0.035, 0.035, 0.036), floor=(0.070, 0.067, 0.062))
STUDIO_EXPOSURE = 1.0


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0)/(e1 - e0), 0, 1)
    return t*t*(3 - 2*t)


def studio_envmap(h=ENV_HEIGHT, exposure=None):
    """[h, 2h, 3] float32 radiance, Mitsuba envmap convention (env_directions 'mitsuba')."""
    k = STUDIO_EXPOSURE if exposure is None else exposure
    d = env_directions(h)
    y = d[..., 1]
    bg = STUDIO_BACKGROUND
    t_up = _smoothstep(0.0, 0.6, y)[..., None]
    t_floor = _smoothstep(0.0, -0.05, y)[..., None]          # soft horizon (~3 deg)
    rad = (np.asarray(bg['horizon'])*(1 - t_up) + np.asarray(bg['top'])*t_up)*(1 - t_floor) \
        + np.asarray(bg['floor'])*t_floor
    edge = math.radians(0.8)                                  # ~1 texel soft edge (anti-aliasing)
    for _, rgb, el, az, w, hh, roll in STUDIO_SOFTBOXES:
        c = sun_direction(el, az)
        r = np.cross((0.0, 1.0, 0.0), c)
        r = unit(r if np.linalg.norm(r) > 1e-6 else (1.0, 0.0, 0.0))
        u = np.cross(c, r)
        cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll))
        r, u = cr*r + sr*u, -sr*r + cr*u
        dc = d @ c
        front = dc > 1e-3
        a = np.arctan(np.where(front, (d @ r)/np.maximum(dc, 1e-3), 1e3))
        b = np.arctan(np.where(front, (d @ u)/np.maximum(dc, 1e-3), 1e3))
        m = _smoothstep(math.radians(w/2) + edge/2, math.radians(w/2) - edge/2, np.abs(a)) * \
            _smoothstep(math.radians(hh/2) + edge/2, math.radians(hh/2) - edge/2, np.abs(b))
        m = np.where(front, m, 0)[..., None]
        rad = rad*(1 - m) + np.asarray(rgb)[None, None]*m
    return (rad*k).astype(np.float32)


def envmap_texel_solid_angles(h):
    """[h, 2h] solid angle of each texel of the vertex-centred-in-theta Mitsuba lat-long map."""
    theta = math.pi*np.arange(h)/(h - 1)
    lo = np.clip(theta - math.pi/(2*(h - 1)), 0, math.pi)
    hi = np.clip(theta + math.pi/(2*(h - 1)), 0, math.pi)
    band = (np.cos(lo) - np.cos(hi))*2*math.pi/(2*h)
    return np.repeat(band[:, None], 2*h, 1)


def project_envmap_sh(env):
    """Order-2 SH [9,3] of a Mitsuba-convention envmap (texel solid-angle quadrature)."""
    h = env.shape[0]
    d = env_directions(h).reshape(-1, 3)
    w = envmap_texel_solid_angles(h).reshape(-1)
    return np.einsum('nk,n,nc->kc', sh_basis(d), w, env.reshape(-1, 3).astype(np.float64))


def build_studio_preset():
    env = studio_envmap()
    return dict(name='studio', description='studio: dark backdrop, rectangular softboxes (environment map, no delta lights)',
                exposure=STUDIO_EXPOSURE, sky_sh=project_envmap_sh(env).tolist(), lights=[],
                envmap_file='envmap.npy', envmap_shape=list(env.shape),
                softboxes=[dict(name=n, rgb=list(c), elevation_deg=e, azimuth_deg=a, width_deg=w, height_deg=hh,
                                roll_deg=ro, centre_direction=sun_direction(e, a).tolist())
                           for n, c, e, a, w, hh, ro in STUDIO_SOFTBOXES],
                background=STUDIO_BACKGROUND,
                sky_sh_note='order-2 SH projection of the envmap (band-limited approximation, only for the diffuse '
                            'contract); the GT lighting is the envmap itself',
                envmap_convention=ENVMAP_CONVENTION)


ENVMAP_CONVENTION = (
    'Mitsuba 3.7 envmap, identity to_world, bitmap = envmap.npy [H=256, W=512, 3] float32 linear RGB radiance '
    '(no scale). Texel (row j, col i) holds the radiance arriving FROM world direction d (unit vector pointing from '
    'the object towards the light): theta = pi*j/(H-1), phi = 2*pi*((i+0.5)/W - 0.5), '
    'd = (-sin(theta)*sin(phi), cos(theta), sin(theta)*cos(phi)); +y up (row 0 = +y pole, row H-1 = -y pole, rows '
    'vertex-centred, columns texel-centred), u=0.5 -> +z, u=0.75 -> -x. Inverse: col = W*(atan2(-x, z)/(2pi) + 0.5) - 0.5, '
    'row = (H-1)*acos(y)/pi. Mitsuba looks the bitmap up with bilinear interpolation. Same convention as '
    'render_lit.env_directions(H, "mitsuba") (verified by render_lit check, experiments/teapot_lit/convention_check.json).')

# ----------------------------------------------------------------------------- envmap

def env_directions(h, convention='mitsuba'):
    """World direction (towards the sky) of each envmap texel, [h, 2h, 3].

    'mitsuba' is the convention measured with `check` (Mitsuba 3.7 envmap, identity
    to_world): columns are texel-centred in phi, rows are vertex-centred in theta
    (row 0 = +y pole, row h-1 = -y pole).  The others are wrong candidates kept for the check.
    """
    w = 2*h
    u = (np.arange(w) + 0.5)/w
    v = np.arange(h)/(h - 1)
    if convention == 'cell_v':          # rows texel-centred instead
        v = (np.arange(h) + 0.5)/h
    theta, phi = np.meshgrid(v*math.pi, (u - 0.5)*2*math.pi, indexing='ij')
    st, ct = np.sin(theta), np.cos(theta)
    if convention in ('mitsuba', 'cell_v'):
        d = (-st*np.sin(phi), ct, st*np.cos(phi))
    elif convention == 'rot180':        # x and z negated (u = 0.5 towards -z)
        d = (st*np.sin(phi), ct, -st*np.cos(phi))
    elif convention == 'mirror_x':
        d = (st*np.sin(phi), ct, st*np.cos(phi))
    elif convention == 'z_up':
        d = (st*np.cos(phi), st*np.sin(phi), ct)
    else:
        raise ValueError(convention)
    return np.stack(d, -1)


def env_radiance(sky_sh, h=ENV_HEIGHT, convention='mitsuba'):
    return sh_basis(env_directions(h, convention)) @ np.asarray(sky_sh)


def mitsuba_emitters(preset, mi, convention='mitsuba'):
    em = {}
    sky = np.asarray(preset['sky_sh'], float)
    if preset.get('envmap') is not None:          # explicit envmap bitmap (studio preset)
        em['sky'] = {'type': 'envmap', 'bitmap': mi.Bitmap(np.ascontiguousarray(preset['envmap'], dtype=np.float32))}
    elif np.abs(sky).max() > 0:
        rad = np.clip(env_radiance(sky, ENV_HEIGHT, convention), 0, None).astype(np.float32)
        em['sky'] = {'type': 'envmap', 'bitmap': mi.Bitmap(np.ascontiguousarray(rad))}
    for i, l in enumerate(preset['lights']):
        if l['type'] == 'directional':
            em['light_%d' % i] = {'type': 'directional', 'direction': (-np.asarray(l['direction'])).tolist(),
                                  'irradiance': {'type': 'rgb', 'value': l['irradiance']}}
        else:
            em['light_%d' % i] = {'type': 'point', 'position': l['position'],
                                  'intensity': {'type': 'rgb', 'value': l['intensity']}}
    return em


def contract_shading(preset, normals, positions, albedo=1.0):
    """Unshadowed contract prediction rgb = a*(T(n) @ sky + sum max(0,n.w) E/pi)."""
    out = unshadowed_transfer(normals) @ np.asarray(preset['sky_sh'])
    for l in preset['lights']:
        if l['type'] == 'directional':
            w = np.asarray(l['direction'])[None]
            e = np.asarray(l['irradiance'])[None]
        else:
            delta = np.asarray(l['position'])[None] - positions
            d2 = (delta**2).sum(-1, keepdims=True)
            w = delta/np.sqrt(d2)
            e = np.asarray(l['intensity'])[None]/d2
        out = out + np.clip((normals*w).sum(-1, keepdims=True), 0, None)*e/math.pi
    return albedo*out

# ----------------------------------------------------------------------------- helpers

def area_matrix(n_in, n_out):
    """[n_out, n_in] box (area) downsampling weights for a possibly non-integer factor."""
    ei = np.arange(n_in + 1)/n_in
    eo = np.arange(n_out + 1)/n_out
    lo = np.maximum(eo[:-1, None], ei[None, :-1])
    hi = np.minimum(eo[1:, None], ei[None, 1:])
    return np.clip(hi - lo, 0, None)*n_out


def downsample(img, m):
    """img [H,W,C] -> [h,w,C] with area weights m [h,H]."""
    return np.einsum('pw,owc->opc', m, np.einsum('oh,hwc->owc', m, img))


def load_cameras():
    return {s: json.loads((MULTIVIEW/('transforms_%s.json' % s)).read_text()) for s in ('train', 'test')}


def make_sensor(mi, c2w, fov_x_deg, res, spp, near, far, rfilter='gaussian'):
    c2w = np.asarray(c2w)
    origin = c2w[:3, 3]
    return mi.load_dict({
        'type': 'perspective', 'fov': fov_x_deg, 'fov_axis': 'x', 'near_clip': near, 'far_clip': far,
        'to_world': mi.ScalarTransform4f().look_at(origin=origin.tolist(), target=(origin - c2w[:3, 2]).tolist(),
                                                   up=c2w[:3, 1].tolist()),
        'sampler': {'type': 'independent', 'sample_count': spp},
        'film': {'type': 'hdrfilm', 'width': res, 'height': res, 'pixel_format': 'rgba',
                 'rfilter': {'type': rfilter}},
    })


def write_png(mi, rgba, path):
    bmp = mi.Bitmap(np.ascontiguousarray(rgba, dtype=np.float32), channel_names=['R', 'G', 'B', 'A'])
    bmp.convert(mi.Bitmap.PixelFormat.RGBA, mi.Struct.Type.UInt8, srgb_gamma=True).write(str(path))


def material_bsdf(scene_dir, material=None):
    """Inner (one-sided) BSDF dict. material None/'diffuse' -> the original diffuse BSDF;
    otherwise a dict(roughness, metallic, specular) for Mitsuba `principled` with the GT
    albedo texture as base_color (as hktex/rendering/heat_kernels_renderer_knn.py)."""
    tex = {'type': 'bitmap', 'filename': str(scene_dir/'albedo.png'), 'raw': False}
    if material is None or material == 'diffuse':
        return {'type': 'diffuse', 'reflectance': tex}
    if material.get('kind') in ('asset', 'asset_diffuse_lobe'):
        raw = lambda name: {'type': 'bitmap', 'filename': str(scene_dir/name), 'raw': True}  # noqa: E731
        bsdf = {'type': 'principled', 'base_color': tex, 'roughness': raw('roughness.png'),
                'metallic': raw('metallic.png'), 'specular': float(material['specular'])}
        if material['kind'] == 'asset_diffuse_lobe':      # pure Disney-diffuse lobe of the same material
            bsdf.update(metallic=0.0, specular=0.0)
        if material.get('normal_map'):
            bsdf = {'type': 'normalmap', 'normalmap': raw('normal.png'), 'bsdf': bsdf}
        return bsdf
    if material.get('kind') == 'texture_aov':    # diffuse 'reflectance' = raw packed texture -> albedo AOV reads it
        return {'type': 'diffuse', 'reflectance': {'type': 'bitmap', 'filename': str(scene_dir/material['file']),
                                                   'raw': True}}
    return {'type': 'principled', 'base_color': tex, 'roughness': float(material['roughness']),
            'metallic': float(material['metallic']), 'specular': float(material['specular'])}


def teapot_scene(mi, scene_dir, emitters, integrator=None, material=None, max_depth=2):
    d = {'type': 'scene',
         'integrator': integrator or {'type': 'path', 'max_depth': max_depth, 'hide_emitters': True},
         'object': {'type': 'obj', 'filename': str(scene_dir/'mesh.obj'), 'face_normals': False,
                    'bsdf': {'type': 'twosided', 'material': material_bsdf(scene_dir, material)}}}
    d.update(emitters)
    return mi.load_dict(d)


def setup(mi, out, mesh_path):
    """Export the GT scene (render_multiview.export_scene) and derive camera clip planes."""
    from splatting_script.reconstruction.render_multiview import export_scene
    scene_dir = out/'scene'
    mesh = export_scene(mesh_path, scene_dir)
    lo, hi = np.asarray(mesh.bounds[0]), np.asarray(mesh.bounds[1])
    receipt = json.loads((MULTIVIEW/'render_receipt.json').read_text())
    centre = (lo + hi)/2
    radius = float(np.linalg.norm(hi - lo)/2)
    distance = receipt['camera_distance']
    near, far = max(1e-3, distance - 2*radius)*0.5, distance + 4*radius
    return scene_dir, dict(lo=lo, hi=hi, centre=centre, radius=radius, near=near, far=far,
                           fov_x=receipt['fov_x_degrees'])


def check_lamps_outside(preset, geo):
    for l in preset['lights']:
        if l['type'] == 'point':
            p = np.asarray(l['position'])
            if np.all((p > geo['lo']) & (p < geo['hi'])):
                raise ValueError('lamp %s inside the mesh bounds' % p)

# ----------------------------------------------------------------------------- check

def cmd_check(args, mi):
    import drjit as dr
    rng = np.random.default_rng(0)
    report = {'mitsuba_version': mi.__version__, 'variant': mi.variant()}

    # 1. Noise-free probe: evaluate the envmap emitter at our texel directions.
    h = 32
    tex = rng.random((h, 2*h, 3)).astype(np.float32) + 0.1
    env = mi.load_dict({'type': 'envmap', 'bitmap': mi.Bitmap(tex)})
    probe = {}
    for conv in ('mitsuba', 'cell_v', 'rot180', 'mirror_x', 'z_up'):
        d = env_directions(h, conv)[1:-1].reshape(-1, 3)        # poles: phi undefined
        si = dr.zeros(mi.SurfaceInteraction3f, len(d))
        si.wi = mi.Vector3f(-d[:, 0], -d[:, 1], -d[:, 2])     # envmap eval looks along -wi
        val = np.array(env.eval(si))
        val = val.T if val.shape[0] == 3 else val
        err = np.abs(val - tex[1:-1].reshape(-1, 3))
        probe[conv] = dict(max_abs=float(err.max()), mean_abs=float(err.mean()))
    report['envmap_eval_probe'] = dict(
        note='random %dx%d bitmap, emitter.eval at candidate texel-centre directions vs texel value '
             '(pole rows excluded; exact match expected for the right convention). si.wi = -d, '
             'i.e. the physical direction towards the sky is -wi' % (h, 2*h),
        results=probe)
    print('probe', json.dumps(probe, indent=1), flush=True)

    # 2. Rendered unit sphere vs the analytic contract prediction.
    albedo = 0.8
    sky = np.asarray(build_preset('sunset', 1.0)['sky_sh']) + np.asarray(
        sky_sh_from_lobes([((0.0, 0.3, 0.1), (1, 0.2, -0.5), 2)]))      # asymmetric sky
    tests = {
        'sky_only': dict(sky_sh=sky.tolist(), lights=[]),
        'directional': dict(sky_sh=np.zeros((9, 3)).tolist(),
                            lights=[dict(type='directional', direction=unit((0.3, 0.8, 0.5)).tolist(),
                                         irradiance=[2.0, 1.5, 1.0])]),
        'point': dict(sky_sh=np.zeros((9, 3)).tolist(),
                      lights=[dict(type='point', position=[2.0, 1.5, 1.0], intensity=[6.0, 4.0, 2.0])]),
    }
    views = {'front': ((0.0, 0.3, 4.0), (0, 1, 0)), 'top': ((0.5, 4.0, -0.6), (0, 0, 1)),
             'back_left': ((-3.0, -1.2, -2.5), (0, 1, 0))}
    res = args.check_resolution
    results = {}
    for tname, preset in tests.items():
        convs = ('mitsuba', 'cell_v', 'rot180', 'mirror_x', 'z_up') if tname == 'sky_only' else ('mitsuba',)
        for conv in convs:
            scene = mi.load_dict(dict({
                'type': 'scene',
                'integrator': {'type': 'aov', 'aovs': 'nn:sh_normal,pp:position',
                               'img': {'type': 'path', 'max_depth': 2, 'hide_emitters': True}},
                'sphere': {'type': 'sphere', 'bsdf': {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': albedo}}},
            }, **mitsuba_emitters(preset, mi, conv)))
            errs, t0 = [], time.time()
            for vname, (origin, up) in views.items():
                sensor = mi.load_dict({
                    'type': 'perspective', 'fov': 35, 'to_world': mi.ScalarTransform4f().look_at(
                        origin=list(origin), target=[0, 0, 0], up=list(up)),
                    'sampler': {'type': 'independent', 'sample_count': args.check_spp if tname == 'sky_only' else 64},
                    'film': {'type': 'hdrfilm', 'width': res, 'height': res, 'pixel_format': 'rgba',
                             'rfilter': {'type': 'box'}}})
                img = np.array(mi.render(scene, sensor=sensor, seed=7))
                rgb, alpha, n, pos = img[..., :3], img[..., 3], img[..., 4:7], img[..., 7:10]
                nlen = np.linalg.norm(n, axis=-1)
                mask = (alpha > 0.9999) & (np.abs(nlen - 1) < 1e-3)
                nn = n[mask]/nlen[mask][:, None]
                pred = contract_shading(preset, nn, pos[mask], albedo)
                errs.append((rgb[mask], pred))
            got = np.concatenate([e[0] for e in errs])
            pred = np.concatenate([e[1] for e in errs])
            err = np.abs(got - pred)
            scale = pred.max()
            sig = pred > 0.1*scale
            rel = err[sig]/pred[sig]
            r = dict(pixels=int(len(got)), pred_max=float(scale),
                     max_abs_err_over_pred_max=float(err.max()/scale),
                     mean_abs_err_over_pred_max=float(err.mean()/scale),
                     p99_abs_err_over_pred_max=float(np.percentile(err, 99)/scale),
                     mean_rel_err=float(rel.mean()), p99_rel_err=float(np.percentile(rel, 99)),
                     mean_signed_rel_err=float(((got[sig] - pred[sig])/pred[sig]).mean()),
                     seconds=round(time.time() - t0, 2))
            key = tname if conv == 'mitsuba' else '%s[%s]' % (tname, conv)
            results[key] = r
            print(key, json.dumps(r), flush=True)
    report['sphere_render_check'] = dict(
        note='unit sphere, diffuse albedo %.2f, box filter, %dx%d, views %s; pixels with full coverage; '
             'prediction = contract_shading (sh.unshadowed_transfer @ sky_sh + max(0,n.w) E/pi); '
             'sky_only[...] rows render the envmap built with a WRONG candidate convention' % (albedo, res, res, list(views)),
        sky_spp=args.check_spp, light_spp=64, envmap_resolution=[ENV_HEIGHT, 2*ENV_HEIGHT], results=results)
    report['convention'] = (
        'Mitsuba 3.7 envmap, identity to_world: texel (row j, col i) of HxW -> theta=pi*j/(H-1), '
        'phi=2pi((i+0.5)/W-0.5), d=(-sin th sin phi, cos th, sin th cos phi) = direction towards the sky; '
        '+y up (row 0 = +y pole), u=0.5 -> +z, u=0.75 -> -x; i.e. u=atan2(-x,z)/2pi+0.5, row=(H-1)acos(y)/pi. '
        'directional: mitsuba direction = -w_l, irradiance = E_l. point: intensity = I_l.')
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'convention_check.json').write_text(json.dumps(report, indent=1))
    print('wrote', args.out/'convention_check.json')

# ----------------------------------------------------------------------------- calibrate

def foreground_p99(rgb, alpha):
    m = alpha > 0.99
    return float(np.percentile(rgb[m].max(-1), 99)) if m.any() else float('nan')


def cmd_calibrate(args, mi):
    scene_dir, geo = setup(mi, args.out, args.mesh)
    cams = load_cameras()['train']['frames'][::12]
    for name in args.presets:
        preset = build_preset(name)
        check_lamps_outside(preset, geo)
        scene = teapot_scene(mi, scene_dir, mitsuba_emitters(preset, mi))
        vals = []
        for i, f in enumerate(cams):
            img = np.array(mi.render(scene, sensor=make_sensor(mi, f['transform_matrix'], geo['fov_x'], 200, 32,
                                                               geo['near'], geo['far']), seed=i))
            vals.append((img[..., :3], img[..., 3]))
        rgb = np.concatenate([v[0][v[1] > 0.99] for v in vals])
        p99 = float(np.percentile(rgb.max(-1), 99))
        mean = rgb.mean(0)
        print('%-12s exposure %.4f  p99 %.4f  mean fg rgb %s  -> suggested exposure %.4f'
              % (name, preset['exposure'], p99, np.round(mean, 4), preset['exposure']*args.target/p99), flush=True)

# ----------------------------------------------------------------------------- render

def render_split(mi, scene, frames, geo, args, pdir, split, seed_base, m128, integrator_png=True):
    v, r = len(frames), args.resolution
    fmt = np.lib.format.open_memmap
    rgb_full = fmt(pdir/('rgb_linear_%s.npy' % split), 'w+', np.float16, (v, r, r, 3))
    a_full = fmt(pdir/('alpha_%s.npy' % split), 'w+', np.float16, (v, r, r))
    rgb_s = np.zeros((v, 128, 128, 3), np.float16)
    a_s = np.zeros((v, 128, 128), np.float16)
    (pdir/split).mkdir(parents=True, exist_ok=True)
    p99s = []
    for i, f in enumerate(frames):
        img = np.array(mi.render(scene, sensor=make_sensor(mi, f['transform_matrix'], geo['fov_x'], r, args.spp,
                                                           geo['near'], geo['far']), seed=seed_base + i))
        rgb_full[i], a_full[i] = img[..., :3], img[..., 3]
        small = downsample(img, m128)
        rgb_s[i], a_s[i] = small[..., :3], small[..., 3]
        write_png(mi, img, pdir/split/(Path(f['file_path']).name + '.png'))
        p99s.append(foreground_p99(img[..., :3], img[..., 3]))
    rgb_full.flush(); a_full.flush()
    np.save(pdir/('rgb_linear_128_%s.npy' % split), rgb_s)
    np.save(pdir/('alpha_128_%s.npy' % split), a_s)
    fg = rgb_s.astype(np.float32)[a_s > 0.99]
    return dict(views=v, p99_fg_maxrgb_mean=float(np.mean(p99s)), p99_fg_maxrgb_range=[float(min(p99s)), float(max(p99s))],
                mean_fg_rgb_128=fg.mean(0).tolist())


def render_small(mi, scene, frames, geo, args, seed_base, m128, spp=None, rfilter='gaussian'):
    """Render every frame at args.resolution and area-downsample ALL channels to 128: [V,128,128,C] f32."""
    out = None
    for i, f in enumerate(frames):
        img = np.array(mi.render(scene, sensor=make_sensor(mi, f['transform_matrix'], geo['fov_x'], args.resolution,
                                                           spp or args.spp, geo['near'], geo['far'], rfilter),
                                 seed=seed_base + i))
        small = downsample(img, m128).astype(np.float32)
        if out is None:
            out = np.zeros((len(frames),) + small.shape, np.float32)
        out[i] = small
    return out


def render_geometry(mi, scene_dir, cams, geo, args, m128, out):
    """Albedo (base colour) AOV + GT per-pixel geometry at 128 for every split.

    albedo/albedo_128_{split}.npy, albedo/alpha_128_{split}.npy  (as the diffuse dataset, now also train)
    geometry/{normal,normal_facing,position,view_dir}_128_{split}.npy, alpha_128_{split}.npy"""
    t0 = time.time()
    adir, gdir = out/'albedo', out/'geometry'
    gdir.mkdir(parents=True, exist_ok=True)
    scene = teapot_scene(mi, scene_dir, {}, material=args.material_dict, integrator={
        'type': 'aov', 'aovs': 'al:albedo,nn:sh_normal,pp:position',
        'img': {'type': 'path', 'max_depth': 2, 'hide_emitters': True}})
    info = {}
    for k, (split, c) in enumerate(cams.items()):
        frames = c['frames']
        (adir/split).mkdir(parents=True, exist_ok=True)
        # channels [R,G,B,A, al.RGB, nn.xyz, pp.xyz]; box filter; all premultiplied by coverage
        small = render_small(mi, scene, frames, geo, args, 7919*k, m128, spp=args.geometry_spp, rfilter='box')
        alpha = small[..., 3]
        alb = small[..., 4:7]
        fg = alpha > 1e-4
        n = small[..., 7:10]
        n = np.where(fg[..., None], n/np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12), 0)
        pos = np.where(fg[..., None], small[..., 10:13]/np.maximum(alpha, 1e-4)[..., None], 0)
        cam_pos = np.array([np.asarray(f['transform_matrix'])[:3, 3] for f in frames])[:, None, None]
        view = cam_pos - pos
        view = np.where(fg[..., None], view/np.maximum(np.linalg.norm(view, axis=-1, keepdims=True), 1e-12), 0)
        facing = np.where(((n*view).sum(-1) < 0)[..., None], -n, n)
        np.save(adir/('albedo_128_%s.npy' % split), alb.astype(np.float16))
        np.save(adir/('alpha_128_%s.npy' % split), alpha.astype(np.float16))
        (adir/('transforms_%s.json' % split)).write_text(json.dumps(c, indent=1))
        for i, f in enumerate(frames[:: max(1, len(frames)//10)] if split == 'train' else frames):
            j = frames.index(f)
            a = small[j]
            write_png(mi, np.concatenate([a[..., 4:7], a[..., 3:4]], -1), adir/split/(Path(f['file_path']).name + '.png'))
        np.save(gdir/('alpha_128_%s.npy' % split), alpha.astype(np.float32))
        np.save(gdir/('normal_128_%s.npy' % split), n.astype(np.float32))
        np.save(gdir/('normal_facing_128_%s.npy' % split), facing.astype(np.float32))
        np.save(gdir/('position_128_%s.npy' % split), pos.astype(np.float32))
        np.save(gdir/('view_dir_128_%s.npy' % split), view.astype(np.float32))
        (gdir/('transforms_%s.json' % split)).write_text(json.dumps(c, indent=1))
        info[split] = dict(views=len(frames), back_facing_fraction=float(((n*view).sum(-1) < 0)[alpha > 0.99].mean()),
                           mean_fg_albedo=alb[alpha > 0.99].mean(0).tolist())
        print('geometry/%s: %d views, %.1fs' % (split, len(frames), time.time() - t0), flush=True)
    info['seconds'] = round(time.time() - t0, 1)
    info['spp'] = args.geometry_spp
    return info


def read_glb_images(glb):
    """Material dict + embedded images (PIL) of a single-material GLB (no trimesh needed)."""
    import io
    import struct
    from PIL import Image
    b = Path(glb).read_bytes()
    n = struct.unpack('<I', b[12:16])[0]
    j = json.loads(b[20:20 + n])
    o = 20 + n
    binary = b[o + 8:o + 8 + struct.unpack('<I', b[o:o + 4])[0]]
    images = []
    for im in j['images']:
        v = j['bufferViews'][im['bufferView']]
        s = v.get('byteOffset', 0)
        images.append(Image.open(io.BytesIO(binary[s:s + v['byteLength']])))
    if len(j['materials']) != 1:
        raise ValueError('expected one material, found %d' % len(j['materials']))
    return j['materials'][0], j['textures'], images


def export_asset_textures(glb, scene_dir):
    """Write scene/{roughness,metallic,normal,rough_metal}.png from the GLB material; returns stats."""
    from PIL import Image
    mat, textures, images = read_glb_images(glb)
    pbr = mat['pbrMetallicRoughness']
    for key in ('roughnessFactor', 'metallicFactor'):
        if pbr.get(key, 1.0) != 1.0:
            raise ValueError('%s != 1 not supported' % key)
    if pbr.get('baseColorFactor', [1, 1, 1, 1])[:3] != [1, 1, 1] or mat['normalTexture'].get('scale', 1.0) != 1.0:
        raise ValueError('baseColorFactor / normal scale != 1 not supported')
    img = lambda t: images[textures[t['index']]['source']]  # noqa: E731
    base = np.asarray(img(pbr['baseColorTexture']).convert('RGB'))
    ref = np.asarray(Image.open(scene_dir/'albedo.png').convert('RGB'))
    if base.shape != ref.shape or np.abs(base.astype(int) - ref.astype(int)).max() > 0:
        raise ValueError('scene/albedo.png differs from the GLB baseColorTexture (texture orientation?)')
    mr = np.asarray(img(pbr['metallicRoughnessTexture']).convert('RGB'))
    rough, metal = mr[..., 1], mr[..., 2]                      # glTF: G = roughness, B = metallic (linear)
    Image.fromarray(rough, 'L').save(scene_dir/'roughness.png')
    Image.fromarray(metal, 'L').save(scene_dir/'metallic.png')
    Image.fromarray(np.stack([rough, metal, np.zeros_like(rough)], -1), 'RGB').save(scene_dir/'rough_metal.png')
    img(mat['normalTexture']).convert('RGB').save(scene_dir/'normal.png')
    spec = mat.get('extensions', {}).get('KHR_materials_specular', {})
    r, m = rough/255.0, metal/255.0
    return dict(glb=str(glb), double_sided=bool(mat.get('doubleSided', False)),
                khr_materials_specular=spec, texture_size=list(rough.shape),
                roughness_texture=dict(mean=float(r.mean()), p50=float(np.median(r)), p95=float(np.percentile(r, 95)),
                                       max=float(r.max())),
                metallic_texture=dict(mean=float(m.mean()), min=float(m.min()), max=float(m.max())),
                base_color_texture_mean_srgb=float(base.mean()/255.0))


def principled_settings(args):
    return dict(roughness=args.roughness, metallic=args.metallic, specular=args.specular)


def cmd_render(args, mi):
    if args.material == 'asset':
        return cmd_render_asset(args, mi)
    if args.material == 'principled':
        return cmd_render_principled(args, mi)
    out = args.out
    scene_dir, geo = setup(mi, out, args.mesh)
    cams = load_cameras()
    if args.max_views:
        cams = {s: dict(c, frames=c['frames'][:args.max_views]) for s, c in cams.items()}
    m128 = area_matrix(args.resolution, 128)
    settings = dict(resolution=args.resolution, spp=args.spp, integrator='path max_depth=2 hide_emitters (direct only)',
                    bsdf='twosided diffuse, GT albedo texture (sRGB->linear)', rfilter='gaussian',
                    variant=mi.variant(), mitsuba_version=mi.__version__, envmap_resolution=[ENV_HEIGHT, 2*ENV_HEIGHT],
                    cameras=str(MULTIVIEW.relative_to(REPO)), fov_x_degrees=geo['fov_x'],
                    near_clip=geo['near'], far_clip=geo['far'],
                    storage='rgb linear, premultiplied by coverage (black background); 128 = area-weighted box downsample')
    summary = dict(settings=settings, mesh_bounds=[geo['lo'].tolist(), geo['hi'].tolist()], presets={})
    for name in args.presets:
        t0 = time.time()
        preset = build_preset(name)
        check_lamps_outside(preset, geo)
        preset['sky_min_radiance'] = sky_min_radiance(preset['sky_sh']).tolist()
        assert min(preset['sky_min_radiance']) >= -1e-6, preset['sky_min_radiance']
        pdir = out/name
        pdir.mkdir(parents=True, exist_ok=True)
        scene = teapot_scene(mi, scene_dir, mitsuba_emitters(preset, mi))
        stats = {}
        for k, (split, c) in enumerate(cams.items()):
            (pdir/('transforms_%s.json' % split)).write_text(json.dumps(c, indent=1))
            stats[split] = render_split(mi, scene, c['frames'], geo, args, pdir, split, 1000003*k, m128)
            print('%s/%s: %d views, %.1fs' % (name, split, len(c['frames']), time.time() - t0), flush=True)
        dt = time.time() - t0
        (pdir/'preset.json').write_text(json.dumps(dict(preset=preset, render_settings=settings, stats=stats,
                                                        seconds=round(dt, 1)), indent=1))
        summary['presets'][name] = dict(lights=preset['lights'], sky_sh=preset['sky_sh'], exposure=preset['exposure'],
                                        sky_min_radiance=preset['sky_min_radiance'], stats=stats, seconds=round(dt, 1))

    if not args.skip_albedo:
        t0 = time.time()
        adir = out/'albedo'
        (adir/'test').mkdir(parents=True, exist_ok=True)
        scene = teapot_scene(mi, scene_dir, {}, integrator={
            'type': 'aov', 'aovs': 'al:albedo', 'img': {'type': 'path', 'max_depth': 2, 'hide_emitters': True}})
        frames = cams['test']['frames']
        alb = np.zeros((len(frames), 128, 128, 3), np.float16)
        alp = np.zeros((len(frames), 128, 128), np.float16)
        for i, f in enumerate(frames):
            img = np.array(mi.render(scene, sensor=make_sensor(mi, f['transform_matrix'], geo['fov_x'], args.resolution,
                                                               min(args.spp, 64), geo['near'], geo['far']), seed=i))
            rgba = np.concatenate([img[..., 4:7], img[..., 3:4]], -1)     # [R,G,B,A,al.R,al.G,al.B]
            small = downsample(rgba, m128)
            alb[i], alp[i] = small[..., :3], small[..., 3]
            write_png(mi, rgba, adir/'test'/(Path(f['file_path']).name + '.png'))
        np.save(adir/'albedo_128_test.npy', alb)
        np.save(adir/'alpha_128_test.npy', alp)
        (adir/'transforms_test.json').write_text(json.dumps(cams['test'], indent=1))
        summary['albedo'] = dict(views=len(frames), channels='aov integrator "albedo" (diffuse reflectance, linear), '
                                 'premultiplied by coverage', seconds=round(time.time() - t0, 1),
                                 mean_fg=alb.astype(np.float32)[alp > 0.99].mean(0).tolist())
        print('albedo: %.1fs' % (time.time() - t0), flush=True)

    summary['files_MB'] = {str(p.relative_to(out)): round(p.stat().st_size/2**20, 2)
                           for p in sorted(out.rglob('*.npy'))}
    (out/'summary.json').write_text(json.dumps(summary, indent=1))
    make_preview(out, args.presets + ([] if args.skip_albedo else ['albedo']), cams['test']['frames'])
    print('wrote', out/'summary.json', out/'preview.png')


def cmd_render_principled(args, mi):
    """Glossy dataset: twosided principled BSDF + diffuse/specular split + GT geometry."""
    out = args.out
    mat = principled_settings(args)
    args.material_dict = mat
    diffuse_mat = dict(mat, metallic=0.0, specular=0.0)
    scene_dir, geo = setup(mi, out, args.mesh)
    cams = load_cameras()
    if args.max_views:
        cams = {s: dict(c, frames=c['frames'][:args.max_views]) for s, c in cams.items()}
    m128 = area_matrix(args.resolution, 128)
    settings = dict(resolution=args.resolution, spp=args.spp, diffuse_part_spp=args.diffuse_spp,
                    integrator='path max_depth=%d hide_emitters (%d bounce(s) of indirect light)'
                               % (args.max_depth, args.max_depth - 2),
                    bsdf='twosided principled, base_color = GT albedo texture (sRGB->linear), '
                         'roughness %g metallic %g specular %g (other principled params at defaults)'
                         % (mat['roughness'], mat['metallic'], mat['specular']),
                    rfilter='gaussian', variant=mi.variant(), mitsuba_version=mi.__version__,
                    envmap_resolution=[ENV_HEIGHT, 2*ENV_HEIGHT],
                    cameras=str(MULTIVIEW.relative_to(REPO)), fov_x_degrees=geo['fov_x'],
                    near_clip=geo['near'], far_clip=geo['far'],
                    storage='rgb linear, premultiplied by coverage (black background); 128 = area-weighted box downsample')
    summary = dict(settings=settings, material=mat, mesh_bounds=[geo['lo'].tolist(), geo['hi'].tolist()], presets={})
    (out/'material.json').write_text(json.dumps(dict(
        bsdf='twosided(principled)', base_color='GT albedo texture scene/albedo.png (sRGB->linear) = albedo/albedo_128_*.npy',
        **mat, other_principled_parameters='Mitsuba defaults (anisotropic 0, spec_tint 0, sheen 0, clearcoat 0, '
                                           'spec_trans 0, flatness 0)',
        mitsuba_dict={'type': 'twosided', 'material': material_bsdf(Path('scene'), mat)},
        integrator={'type': 'path', 'max_depth': args.max_depth, 'hide_emitters': True},
        diffuse_part_material=diffuse_mat), indent=1))

    if not args.skip_albedo:
        summary['geometry'] = render_geometry(mi, scene_dir, cams, geo, args, m128, out)
    albedo = {s: np.load(out/'albedo'/('albedo_128_%s.npy' % s)).astype(np.float32) for s in cams}

    for name in args.presets:
        t0 = time.time()
        preset = build_preset(name)
        check_lamps_outside(preset, geo)
        preset['sky_min_radiance'] = sky_min_radiance(preset['sky_sh']).tolist()
        pdir = out/name
        pdir.mkdir(parents=True, exist_ok=True)
        emitters = mitsuba_emitters(preset, mi)
        scene = teapot_scene(mi, scene_dir, emitters, material=mat, max_depth=args.max_depth)
        scene_d = teapot_scene(mi, scene_dir, emitters, material=diffuse_mat, max_depth=args.max_depth)
        stats, times = {}, {}
        for k, (split, c) in enumerate(cams.items()):
            (pdir/('transforms_%s.json' % split)).write_text(json.dumps(c, indent=1))
            t1 = time.time()
            stats[split] = render_split(mi, scene, c['frames'], geo, args, pdir, split, 1000003*k, m128)
            t2 = time.time()
            # same seeds as the full render (shared camera samples -> correlated noise in the difference)
            lobe = render_small(mi, scene_d, c['frames'], geo, args, 1000003*k, m128, spp=args.diffuse_spp)[..., :3]
            t3 = time.time()
            rgb = np.load(pdir/('rgb_linear_128_%s.npy' % split)).astype(np.float32)
            a = np.load(pdir/('alpha_128_%s.npy' % split)).astype(np.float32)
            dif = (1 - mat['metallic'])*lobe
            spec = rgb - dif
            alb = albedo[split]
            ok = (a > 0.99)[..., None] & (alb > 1e-3)
            shading = np.where(ok, lobe/np.maximum(alb, 1e-3), 0)
            np.save(pdir/('diffuse_lobe_128_%s.npy' % split), lobe.astype(np.float32))
            np.save(pdir/('diffuse_linear_128_%s.npy' % split), dif.astype(np.float32))
            np.save(pdir/('specular_linear_128_%s.npy' % split), spec.astype(np.float32))
            np.save(pdir/('diffuse_shading_128_%s.npy' % split), shading.astype(np.float32))
            fg = a > 0.99
            stats[split].update(specular_energy_fraction=float(spec[fg].sum()/max(rgb[fg].sum(), 1e-20)),
                                specular_negative_fraction=float((spec[fg] < 0).mean()),
                                mean_fg_diffuse_linear=dif[fg].mean(0).tolist(),
                                mean_fg_specular_linear=spec[fg].mean(0).tolist())
            times[split] = dict(full_seconds=round(t2 - t1, 1), diffuse_part_seconds=round(t3 - t2, 1))
            print('%s/%s: %d views, full %.1fs, diffuse part %.1fs, specular fraction %.3f'
                  % (name, split, len(c['frames']), t2 - t1, t3 - t2, stats[split]['specular_energy_fraction']), flush=True)
        dt = time.time() - t0
        (pdir/'preset.json').write_text(json.dumps(dict(preset=preset, render_settings=settings, material=mat,
                                                        stats=stats, times=times, seconds=round(dt, 1)), indent=1))
        summary['presets'][name] = dict(lights=preset['lights'], sky_sh=preset['sky_sh'], exposure=preset['exposure'],
                                        stats=stats, times=times, seconds=round(dt, 1))
    summary['files_MB'] = {str(p.relative_to(out)): round(p.stat().st_size/2**20, 2)
                           for p in sorted(out.rglob('*.npy'))}
    (out/'summary.json').write_text(json.dumps(summary, indent=1))
    make_preview(out, args.presets + ([] if args.skip_albedo else ['albedo']), cams['test']['frames'])
    print('wrote', out/'summary.json', out/'preview.png')


def asset_settings(args):
    return dict(kind='asset', specular=args.asset_specular, normal_map=args.normal_map == 'on')


def build_any_preset(name):
    if name == 'studio':
        p = build_studio_preset()
        return p, studio_envmap()
    return build_preset(name), None


def render_material_aovs(mi, scene_dir, cams, geo, args, m128, out):
    """Per-pixel GT roughness / metallic texture values at 128 (premultiplied by coverage, box filter)."""
    t0 = time.time()
    mdir = out/'material'
    mdir.mkdir(parents=True, exist_ok=True)
    scene = teapot_scene(mi, scene_dir, {}, material=dict(kind='texture_aov', file='rough_metal.png'), integrator={
        'type': 'aov', 'aovs': 'al:albedo', 'img': {'type': 'path', 'max_depth': 2, 'hide_emitters': True}})
    info = {}
    for k, (split, c) in enumerate(cams.items()):
        small = render_small(mi, scene, c['frames'], geo, args, 7919*k, m128, spp=args.geometry_spp, rfilter='box')
        alpha = small[..., 3]
        np.save(mdir/('roughness_128_%s.npy' % split), small[..., 4].astype(np.float32))
        np.save(mdir/('metallic_128_%s.npy' % split), small[..., 5].astype(np.float32))
        np.save(mdir/('alpha_128_%s.npy' % split), alpha.astype(np.float32))
        fg = alpha > 0.99
        info[split] = dict(views=len(c['frames']), mean_fg_roughness=float(small[..., 4][fg].mean()),
                           p95_fg_roughness=float(np.percentile(small[..., 4][fg], 95)),
                           mean_fg_metallic=float(small[..., 5][fg].mean()))
    info['seconds'] = round(time.time() - t0, 1)
    print('material AOVs: %.1fs' % info['seconds'], flush=True)
    return info


def cmd_render_asset(args, mi):
    """Real-material (glTF) dataset: twosided(normalmap(principled(textures))) + material/geometry AOVs."""
    out = args.out
    mat = asset_settings(args)
    scene_dir, geo = setup(mi, out, args.mesh)
    tex_info = export_asset_textures(args.asset_glb, scene_dir)
    has_diffuse = tex_info['metallic_texture']['min'] < 1.0
    cams = load_cameras()
    if args.max_views:
        cams = {s: dict(c, frames=c['frames'][:args.max_views]) for s, c in cams.items()}
    m128 = area_matrix(args.resolution, 128)
    settings = dict(resolution=args.resolution, spp=args.spp,
                    integrator='path max_depth=%d hide_emitters (%d bounce(s) of indirect light)'
                               % (args.max_depth, args.max_depth - 2),
                    bsdf='twosided(%sprincipled(base_color=baseColorTexture sRGB, roughness=metallicRoughness.G raw, '
                         'metallic=metallicRoughness.B raw, specular=%g))'
                         % ('normalmap(' if mat['normal_map'] else '', mat['specular']) + (')' if mat['normal_map'] else ''),
                    rfilter='gaussian', variant=mi.variant(), mitsuba_version=mi.__version__,
                    envmap_resolution=[ENV_HEIGHT, 2*ENV_HEIGHT],
                    cameras=str(MULTIVIEW.relative_to(REPO)), fov_x_degrees=geo['fov_x'],
                    near_clip=geo['near'], far_clip=geo['far'],
                    storage='rgb linear, premultiplied by coverage (black background); 128 = area-weighted box downsample')
    base_spp = args.spp
    settings['delta_light_spp'] = args.delta_light_spp or base_spp
    settings['spp_note'] = ('spp = %d for presets without delta lights (envmap only), %d for presets with directional/point '
                            'lights (near-mirror glints are high variance)' % (base_spp, settings['delta_light_spp']))
    summary = dict(settings=settings, material=mat, textures=tex_info,
                   mesh_bounds=[geo['lo'].tolist(), geo['hi'].tolist()], presets={})
    if args.skip_albedo and (out/'summary.json').exists():     # resume: keep AOV info + earlier presets
        old = json.loads((out/'summary.json').read_text())
        summary.update({k: old[k] for k in ('geometry', 'material_aovs') if k in old})
        summary['presets'].update(old.get('presets', {}))
    out.mkdir(parents=True, exist_ok=True)
    (out/'material.json').write_text(json.dumps(dict(
        bsdf='twosided(normalmap(principled))' if mat['normal_map'] else 'twosided(principled)',
        source=tex_info,
        base_color='glTF baseColorTexture = scene/albedo.png (sRGB->linear) = albedo/albedo_128_*.npy (premultiplied)',
        roughness='glTF metallicRoughnessTexture G channel = scene/roughness.png (raw/linear) = '
                  'material/roughness_128_*.npy (premultiplied by coverage)',
        metallic='glTF metallicRoughnessTexture B channel = scene/metallic.png (raw/linear) = '
                 'material/metallic_128_*.npy (premultiplied); == 1.0 everywhere on this asset',
        specular=mat['specular'],
        specular_note='Mitsuba principled `specular` (dielectric F0 = 0.08*specular) set to the KHR_materials_specular '
                      'specularFactor as requested; with metallic == 1 it has no effect (Fresnel = Schlick(base_color)). '
                      'The strict glTF->Disney mapping would be 0.5*specularFactor.',
        normal_map=('scene/normal.png (glTF normalTexture, raw, OpenGL/+Y convention, used without green flip: the GLB '
                    'TANGENT frame has w=+1 and T ~ dp/du, matching Mitsuba normalmap s=dp_du, t=n x s)'
                    if mat['normal_map'] else 'off'),
        roughness_convention='principled roughness = glTF perceptual roughness (GGX alpha = roughness^2)',
        energy_split='metallic == 1 -> principled diffuse weight (1-metallic) = 0: the image is 100% specular '
                     '(metallic GGX lobe, Fresnel Schlick(base_color)), interreflections included' if not has_diffuse
                     else 'metallic < 1 somewhere: diffuse_lobe/diffuse_linear/specular_linear written per preset',
        other_principled_parameters='Mitsuba defaults (anisotropic 0, spec_tint 0, sheen 0, clearcoat 0, spec_trans 0)',
        mitsuba_dict={'type': 'twosided', 'material': material_bsdf(Path('scene'), mat)},
        integrator={'type': 'path', 'max_depth': args.max_depth, 'hide_emitters': True},
        geometry_note='geometry/normal* are the interpolated mesh shading normals WITHOUT the normal map'), indent=1))

    if not args.skip_albedo:
        args.material_dict = 'diffuse'            # albedo AOV of diffuse(base colour) = base colour
        summary['geometry'] = render_geometry(mi, scene_dir, cams, geo, args, m128, out)
        summary['material_aovs'] = render_material_aovs(mi, scene_dir, cams, geo, args, m128, out)
    metallic = {s: np.load(out/'material'/('metallic_128_%s.npy' % s)).astype(np.float32) for s in cams}
    albedo = {s: np.load(out/'albedo'/('albedo_128_%s.npy' % s)).astype(np.float32) for s in cams}

    for name in args.presets:
        t0 = time.time()
        preset, env = build_any_preset(name)
        check_lamps_outside(preset, geo)
        pdir = out/name
        pdir.mkdir(parents=True, exist_ok=True)
        if env is not None:
            np.save(pdir/'envmap.npy', env)
            mi.Bitmap(env).write(str(pdir/'envmap.exr'))
            write_png(mi, np.concatenate([np.clip(env, 0, 1), np.ones(env.shape[:2] + (1,), np.float32)], -1),
                      pdir/'envmap_preview.png')
        preset['sky_min_radiance'] = sky_min_radiance(preset['sky_sh']).tolist()
        args.spp = settings['delta_light_spp'] if preset['lights'] else base_spp
        scene = teapot_scene(mi, scene_dir, mitsuba_emitters(dict(preset, envmap=env), mi),
                             material=mat, max_depth=args.max_depth)
        stats, times = {}, {}
        for k, (split, c) in enumerate(cams.items()):
            (pdir/('transforms_%s.json' % split)).write_text(json.dumps(c, indent=1))
            t1 = time.time()
            stats[split] = render_split(mi, scene, c['frames'], geo, args, pdir, split, 1000003*k, m128)
            times[split] = dict(full_seconds=round(time.time() - t1, 1))
            rgb = np.load(pdir/('rgb_linear_128_%s.npy' % split)).astype(np.float32)
            a = np.load(pdir/('alpha_128_%s.npy' % split)).astype(np.float32)
            fg = a > 0.99
            big = rgb[fg].max(-1) > 1
            stats[split].update(spp=args.spp, max_fg_rgb_128=float(rgb[fg].max()),
                                p999_fg_maxrgb_128=float(np.percentile(rgb[fg].max(-1), 99.9)),
                                fraction_fg_px_above_1_128=float(big.mean()),
                                energy_fraction_in_px_above_1_128=float(rgb[fg][big].sum()/max(rgb[fg].sum(), 1e-20)),
                                nonfinite_full=int((~np.isfinite(np.load(pdir/('rgb_linear_%s.npy' % split), mmap_mode='r'))).sum()))
            if has_diffuse:
                t2 = time.time()
                scene_d = teapot_scene(mi, scene_dir, mitsuba_emitters(dict(preset, envmap=env), mi),
                                       material=dict(mat, kind='asset_diffuse_lobe'), max_depth=args.max_depth)
                lobe = render_small(mi, scene_d, c['frames'], geo, args, 1000003*k, m128)[..., :3]
                dif = np.where(a[..., None] > 1e-4, (1 - metallic[split]/np.maximum(a, 1e-4))[..., None], 0)*lobe
                spec = rgb - dif
                alb = albedo[split]
                ok = (a > 0.99)[..., None] & (alb > 1e-3)
                np.save(pdir/('diffuse_lobe_128_%s.npy' % split), lobe.astype(np.float32))
                np.save(pdir/('diffuse_linear_128_%s.npy' % split), dif.astype(np.float32))
                np.save(pdir/('specular_linear_128_%s.npy' % split), spec.astype(np.float32))
                np.save(pdir/('diffuse_shading_128_%s.npy' % split),
                        np.where(ok, lobe/np.maximum(alb, 1e-3), 0).astype(np.float32))
                stats[split]['specular_energy_fraction'] = float(spec[fg].sum()/max(rgb[fg].sum(), 1e-20))
                times[split]['diffuse_part_seconds'] = round(time.time() - t2, 1)
            else:
                stats[split]['specular_energy_fraction'] = 1.0
            print('%s/%s: %d views, %.1fs, p99 fg %.3f, max fg(128) %.3f' % (
                name, split, len(c['frames']), times[split]['full_seconds'], stats[split]['p99_fg_maxrgb_mean'],
                stats[split]['max_fg_rgb_128']), flush=True)
        dt = time.time() - t0
        (pdir/'preset.json').write_text(json.dumps(dict(preset=preset, render_settings=settings, material=mat,
                                                        spp=args.spp, stats=stats, times=times, seconds=round(dt, 1)),
                                                   indent=1))
        summary['presets'][name] = dict(lights=preset['lights'], sky_sh=preset['sky_sh'], exposure=preset['exposure'],
                                        spp=args.spp, stats=stats, times=times, seconds=round(dt, 1))
        (out/'summary.json').write_text(json.dumps(summary, indent=1))
    summary['files_MB'] = {str(p.relative_to(out)): round(p.stat().st_size/2**20, 2)
                           for p in sorted(out.rglob('*.npy'))}
    (out/'summary.json').write_text(json.dumps(summary, indent=1))
    make_preview(out, list(summary['presets']) + ['albedo'], cams['test']['frames'])
    print('wrote', out/'summary.json', out/'preview.png')


def make_preview(out, rows, frames, n_cols=4, tile=200):
    from PIL import Image, ImageDraw
    idx = np.linspace(0, len(frames) - 1, min(n_cols, len(frames))).round().astype(int)
    label_w = 110
    sheet = Image.new('RGB', (label_w + tile*len(idx), tile*len(rows)), (40, 40, 40))
    draw = ImageDraw.Draw(sheet)
    for r, name in enumerate(rows):
        draw.text((8, r*tile + tile//2 - 6), name, fill=(230, 230, 230))
        for c, i in enumerate(idx):
            p = out/name/'test'/(Path(frames[i]['file_path']).name + '.png')
            im = Image.open(p).convert('RGBA').resize((tile, tile), Image.LANCZOS)
            bg = Image.new('RGBA', im.size, (40, 40, 40, 255))
            sheet.paste(Image.alpha_composite(bg, im).convert('RGB'), (label_w + c*tile, r*tile))
    sheet.save(out/'preview.png')

# ----------------------------------------------------------------------------- main

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument('command', choices=('check', 'calibrate', 'render', 'presets'))
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--mesh', type=Path, default=DEFAULT_MESH)
    p.add_argument('--presets', nargs='+', default=list(EXPOSURE))
    p.add_argument('--resolution', type=int, default=800)
    p.add_argument('--spp', type=int, default=256)
    p.add_argument('--max-views', type=int, default=0, help='limit views per split (smoke tests)')
    p.add_argument('--skip-albedo', action='store_true')
    p.add_argument('--target', type=float, default=0.9, help='calibrate: target foreground p99')
    p.add_argument('--check-resolution', type=int, default=256)
    p.add_argument('--check-spp', type=int, default=1024)
    p.add_argument('--variant', default='cuda_ad_rgb')
    p.add_argument('--material', choices=('diffuse', 'principled', 'asset'), default='diffuse',
                   help='principled: glossy dataset; asset: the GLB\'s own textured material (see module docstring); '
                        'diffuse: original behaviour')
    p.add_argument('--asset-glb', type=Path, default=ASSET_GLB, help='asset: GLB whose material is used')
    p.add_argument('--asset-specular', type=float, default=0.9588235331131083,
                   help='asset: principled specular (default: KHR_materials_specular specularFactor)')
    p.add_argument('--normal-map', choices=('on', 'off'), default='on', help='asset: apply the GLB normal map')
    p.add_argument('--delta-light-spp', type=int, default=0,
                   help='asset: spp for presets with directional/point lights (default: --spp)')
    p.add_argument('--roughness', type=float, default=0.3)
    p.add_argument('--metallic', type=float, default=0.0)
    p.add_argument('--specular', type=float, default=0.5)
    p.add_argument('--max-depth', type=int, default=3, help='principled/asset only (diffuse keeps max_depth=2)')
    p.add_argument('--diffuse-spp', type=int, default=256, help='principled: spp of the diffuse-part render')
    p.add_argument('--geometry-spp', type=int, default=16, help='principled: spp of the albedo/geometry AOV pass')
    args = p.parse_args(argv)

    if args.command == 'presets':                 # no Mitsuba needed
        for name in args.presets:
            pr = build_preset(name)
            pr['sky_min_radiance'] = sky_min_radiance(pr['sky_sh']).tolist()
            print(json.dumps(pr, indent=1))
        return
    import mitsuba as mi
    mi.set_variant(args.variant)
    {'check': cmd_check, 'calibrate': cmd_calibrate, 'render': cmd_render}[args.command](args, mi)


if __name__ == '__main__':
    main()
