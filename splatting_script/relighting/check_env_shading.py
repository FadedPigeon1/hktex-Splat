"""Self-test of the learned environment map (--env-map) and per-pixel material (--material-channels).

1. gradcheck (float64): EnvPrefilter pyramid + trilinear sample (map and per-pixel roughness), env_to_sh,
   principled_radiance with per-pixel roughness/metallic/specular and an environment, and
   LearnedLighting.radiance with an environment map + material channels (all learned parameters + material_raw).
2. Prefilter accuracy: sparse pyramid level vs brute-force GGX convolution (no threshold, full grid); glossy env
   lookup vs GGX importance-sampled Monte Carlo of the same (bilinear) map; SH round trip; env path vs SH path
   on an SH sky.
3. Identity with the original repository (modules loaded side by side, the original learned_lighting bound to the
   original principled): principled_radiance (scalar material), LearnedLighting.radiance, shade_batch (principled
   and lambert), forward and gradients bit for bit when --env-map / --material-channels are off.
4. Self-consistency: synthetic rows rendered by this model with a known environment + per-pixel material, then
   recovered from a grey start: (a) environment with the true material injected, (b) environment + per-pixel
   material jointly.

    python -B -m splatting_script.relighting.check_env_shading [--original /path/to/hktex] [--output report.json]
"""
import argparse
import contextlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from hktex_splatting.training import principled as P

def rand(g, *shape, dtype=torch.float64, device='cpu'):
    return torch.rand(*shape, generator=g, dtype=dtype).to(device)


def test_map(h, w, dtype=torch.float64, device='cpu'):
    """Positive test environment [1,h,w,3]: sky gradient + a few bright compact patches."""
    d, _ = P.env_grid(h, w, dtype, device)
    sky = .3+.4*d[..., 1:2].clamp_min(0)*torch.tensor([.6, .8, 1.], dtype=dtype, device=device)
    for centre, colour, k in (((.5, .7, .3), (6., 5., 4.), 60.), ((-.6, .1, -.5), (1., 2., 3.), 25.), ((0., -.2, 1.), (2., .5, .5), 120.)):
        c = F.normalize(torch.tensor(centre, dtype=dtype, device=device), dim=0)
        sky = sky+torch.tensor(colour, dtype=dtype, device=device)*torch.exp(k*((d*c).sum(-1, keepdim=True)-1))
    return sky[None]


# ------------------------------------------------------------------------------------------------- gradients
def check_gradients():
    out = {}
    g = torch.Generator().manual_seed(0)
    pre = P.EnvPrefilter(8, 16, dtype=torch.float64)
    maps = (.2+rand(g, 2, 8, 16, 3)).requires_grad_(True)
    n = 7
    d = F.normalize(rand(g, n, 3)-.5, dim=-1)
    index = torch.tensor([0, 1, 1, 0, 1, 0, 0])
    # roughness at non-integer pyramid coordinates (piecewise-linear lookup)
    t = torch.tensor([.3, 1.4, 2.6, .7, 3.2, 1.9, 2.2], dtype=torch.float64)
    roughness = (pre.alpha0*2**t).sqrt().requires_grad_(True)
    fn = lambda m, r: pre.sample(pre.pyramid(m), index, d, r)  # noqa: E731
    out['env_pyramid_sample'] = bool(torch.autograd.gradcheck(fn, (maps, roughness), eps=1e-6, atol=1e-6, rtol=1e-4))
    out['env_to_sh'] = bool(torch.autograd.gradcheck(P.env_to_sh, (maps,), eps=1e-6, atol=1e-6, rtol=1e-4))
    # principled_radiance: per-pixel material + environment.
    N, L = 6, 2
    normal = F.normalize(torch.tensor([0., 1., 0.], dtype=torch.float64)+.4*(rand(g, N, 3)-.5), dim=-1)
    view = torch.tensor([0., 1., .8], dtype=torch.float64)+.5*(rand(g, N, 3)-.5)
    w = F.normalize(torch.tensor([.3, 1., .2], dtype=torch.float64)+.6*(rand(g, N, L, 3)-.5), dim=-1)
    args = dict(base=.1+.8*rand(g, N, 3), sky_transfer=.2*rand(g, N, 9), sky=.3*rand(g, N, 9, 3), light_e=1+2*rand(g, N, L, 3),
                roughness=.25+.5*rand(g, N), metallic=rand(g, N), specular=rand(g, N))
    vis = (rand(g, N, L) > .2).double()
    idx = torch.tensor([0, 1, 0, 1, 1, 0])
    for diffuse in ('burley', 'lambert'):
        names = ['base', 'sky_transfer', 'sky', 'light_e', 'roughness', 'metallic', 'specular']
        tensors = [args[k].clone().requires_grad_(True) for k in names]+[maps]

        def f(base, sky_transfer, sky, light_e, roughness, metallic, specular, m):
            pyr = pre.pyramid(m)
            env = lambda dd, r: pre.sample(pyr, idx, dd, r)  # noqa: E731
            return P.principled_radiance(base, normal, view, sky_transfer, sky, w, light_e, vis, roughness, metallic, specular,
                                         diffuse=diffuse, environment=env)
        out['principled_per_pixel_env_'+diffuse] = bool(torch.autograd.gradcheck(f, tensors, eps=1e-6, atol=1e-6, rtol=1e-4))

        def f_sh(base, sky_transfer, sky, light_e, roughness, metallic, specular):
            return P.principled_radiance(base, normal, view, sky_transfer, sky, w, light_e, vis, roughness, metallic, specular,
                                         diffuse=diffuse)
        out['principled_per_pixel_sh_'+diffuse] = bool(torch.autograd.gradcheck(f_sh, tensors[:-1], eps=1e-6, atol=1e-6, rtol=1e-4))
    # Module: all learned parameters incl. the environment, plus material_raw.
    from hktex_splatting.training.learned_lighting import LearnedLighting
    from torch.func import functional_call
    lighting = LearnedLighting(['a', 'b'], [1, 2])
    lighting.enable_geometry([['directional'], ['directional', 'point']],
                             [[[.3, 1., .2]], [[.1, 1., -.3], [0, 0, 0]]], [[[0, 0, 0]], [[0, 0, 0], [.5, 2., .5]]], scale=1.)
    lighting.enable_material(roughness=.4, metallic=.2, specular=.5, channels=['roughness', 'metallic'])
    lighting.enable_environment(8, 16)
    lighting = lighting.double()
    with torch.no_grad():
        lighting.log_env.add_(.3*torch.randn_like(lighting.log_env))
        lighting.log_lights.add_(.2*torch.randn_like(lighting.log_lights))
    preset = torch.tensor([0, 1, 1, 0, 1, 1])
    basis = torch.cat([args['sky_transfer'], torch.zeros(6, 2, dtype=torch.float64)], 1)
    position = .2*torch.randn(6, 3, dtype=torch.float64)
    keys = ['log_env', 'log_lights', 'light_direction', 'light_position', 'specular_logit']
    raw = torch.randn(6, 2, dtype=torch.float64, requires_grad=True)

    class Wrap(torch.nn.Module):
        def __init__(self, inner):
            super().__init__(); self.inner = inner

        def forward(self, b, mr):
            return self.inner.radiance(b, basis, preset, (position, normal, vis, view), mr)
    wrap = Wrap(lighting)
    values = [getattr(lighting, k).detach().clone().requires_grad_(True) for k in keys]
    base = args['base'].clone().requires_grad_(True)
    fm = lambda b, mr, *v: functional_call(wrap, {'inner.'+k: x for k, x in zip(keys, v)}, (b, mr))  # noqa: E731
    out['learned_lighting_env_channels_all_parameters'] = bool(torch.autograd.gradcheck(
        fm, [base, raw, *values], eps=1e-6, atol=1e-6, rtol=1e-4))
    return out


# ------------------------------------------------------------------------------------------------- accuracy
def brute_prefilter(maps, d, alpha):
    """Dense GGX prefilter of maps [1,h,w,3] (no threshold, full input grid) at directions d [N,3]."""
    _, h, w, _ = maps.shape
    dirs, omega = P.env_grid(h, w, maps.dtype, maps.device)
    weight = P.ggx_prefilter_weight(d@dirs.reshape(-1, 3).T, alpha)*omega.reshape(-1)
    return (weight/weight.sum(1, keepdim=True))@maps.reshape(-1, 3)


def mc_env_glossy(n, v, pre, pyramid, roughness, f0, samples=1 << 18, seed=0):
    """GGX importance-sampled MC of int f_spec L(l) cos dl over the bilinear level-0 map (no occlusion)."""
    g = torch.Generator(device=n.device).manual_seed(seed)
    alpha2 = roughness**4
    out = []
    for i in range(len(n)):
        u1, u2 = (torch.rand(samples, generator=g, device=n.device, dtype=n.dtype) for _ in range(2))
        cos_h = torch.sqrt((1-u1)/(1+(alpha2-1)*u1)); sin_h = (1-cos_h**2).clamp_min(0).sqrt(); phi = 2*math.pi*u2
        ni = n[i]
        t = F.normalize(torch.linalg.cross(ni, torch.tensor([1., 0, 0], dtype=n.dtype, device=n.device) if abs(float(ni[0])) < .9
                                           else torch.tensor([0, 1., 0], dtype=n.dtype, device=n.device)), dim=0)
        b = torch.linalg.cross(ni, t)
        h = sin_h[:, None]*torch.cos(phi)[:, None]*t+sin_h[:, None]*torch.sin(phi)[:, None]*b+cos_h[:, None]*ni
        vi = F.normalize(v[i], dim=0)
        vh = (h*vi).sum(-1)
        l = F.normalize(2*vh[:, None]*h-vi, dim=-1)
        nl, nv = (l*ni).sum(-1), float((vi*ni).sum())
        ok = (nl > 0) & (vh > 0)
        G = P.ggx_masking(nl.clamp_min(0), alpha2)*P.ggx_masking(torch.tensor(nv, dtype=n.dtype, device=n.device), alpha2)
        Fr = f0+(1-f0)*(1-vh.clamp(0, 1))**5
        weight = torch.where(ok, Fr*G*vh/(cos_h*nv), 0.)
        radiance = P.env_bilinear(pyramid[0], torch.zeros(samples, dtype=torch.long, device=n.device), l)
        out.append((weight[:, None]*radiance).mean(0))
    return torch.stack(out)


def check_accuracy(device):
    out = {}
    torch.manual_seed(1)
    for h in (32, 64):
        started = time.perf_counter()
        pre = P.EnvPrefilter(h, 2*h, device=device, dtype=torch.float64)
        build = time.perf_counter()-started
        maps = test_map(h, 2*h, device=device)
        pyramid = pre.pyramid(maps)
        rows = {}
        for k, level in enumerate(pre.levels):
            alpha, hk, wk = level[:3]
            d, _ = P.env_grid(hk, wk, torch.float64, device)
            ref = brute_prefilter(maps, d.reshape(-1, 3), alpha)
            got = pyramid[k+1][0].reshape(-1, 3)
            rows['level_%d_roughness_%.3f' % (k+1, alpha**.5)] = dict(
                grid=[hk, wk], relative_l2_vs_dense_full_res=float((got-ref).norm()/ref.norm()))
        out['prefilter_%dx%d' % (h, 2*h)] = dict(build_seconds=build, nonzeros=pre.nnz, levels=rows,
                                                  level_roughness=[a**.5 for a in pre.alphas])
    # Glossy env lookup vs MC (64x128 map, ao = 1), several roughness values.
    h = 64
    pre = P.EnvPrefilter(h, 2*h, device=device, dtype=torch.float64)
    maps = test_map(h, 2*h, device=device)
    pyramid = pre.pyramid(maps)
    n = F.normalize(torch.randn(8, 3, dtype=torch.float64, device=device)*.5+torch.tensor([0, 1., 0], dtype=torch.float64, device=device), dim=-1)
    v = F.normalize(n+.6*torch.randn(8, 3, dtype=torch.float64, device=device), dim=-1)
    v = torch.where(((v*n).sum(-1, keepdim=True) > .2), v, n)
    transfer = torch.zeros(8, 9, dtype=torch.float64, device=device); transfer[:, 0] = P.SH_C[0]
    zero = lambda *s: torch.zeros(*s, dtype=torch.float64, device=device)  # noqa: E731
    index = torch.zeros(8, dtype=torch.long, device=device)
    mc = {}
    for roughness in (.1, .2, .3, .5, .8):
        r = torch.tensor(roughness, dtype=torch.float64, device=device)
        _, parts = P.principled_radiance(zero(8, 3), n, v, transfer, zero(8, 9, 3), zero(8, 0, 3), zero(8, 0, 3), zero(8, 0),
                                         r, torch.tensor(0., dtype=torch.float64, device=device),
                                         torch.tensor(.5, dtype=torch.float64, device=device), parts=True,
                                         environment=lambda d, rr: pre.sample(pyramid, index, d, rr))
        ref = mc_env_glossy(n, v, pre, pyramid, roughness, .04)
        rel = (parts['specular_sky']-ref).norm(dim=-1)/ref.norm(dim=-1)
        mc['roughness_%.2f' % roughness] = dict(mean_relative_error=float(rel.mean()), max_relative_error=float(rel.max()))
    out['glossy_env_vs_monte_carlo_64x128'] = mc
    # SH round trip and env path vs SH path on an SH sky.
    preset = json.loads(Path('experiments/teapot_lit/day/preset.json').read_text())['preset']
    sky = torch.tensor(preset['sky_sh'], dtype=torch.float64, device=device)
    env = P.env_from_sh(sky[None], 64, 128)
    out['sh_round_trip_relative_error_64x128'] = float((P.env_to_sh(env)[0]-sky).norm()/sky.norm())
    pyramid = pre.pyramid(env.clamp_min(0))
    cmp = {}
    for roughness in (.1, .3, .6):
        r = torch.tensor(roughness, dtype=torch.float64, device=device)
        args = (zero(8, 3), n, v, transfer, sky.expand(8, 9, 3), zero(8, 0, 3), zero(8, 0, 3), zero(8, 0), r,
                torch.tensor(0., dtype=torch.float64, device=device), torch.tensor(.5, dtype=torch.float64, device=device))
        _, a = P.principled_radiance(*args, parts=True)
        _, b = P.principled_radiance(*args, parts=True, environment=lambda d, rr: pre.sample(pyramid, index, d, rr))
        ref = mc_env_glossy(n, v, pre, [env], roughness, .04)
        cmp['roughness_%.2f' % roughness] = dict(
            sh_path_vs_mc=float(((a['specular_sky']-ref).norm(dim=-1)/ref.norm(dim=-1)).mean()),
            env_path_vs_mc=float(((b['specular_sky']-ref).norm(dim=-1)/ref.norm(dim=-1)).mean()))
    out['sh_sky_env_path_vs_sh_path'] = cmp
    return out


# ------------------------------------------------------------------------------------------------- identity
def load_original(root):
    """Original principled / learned_lighting / reference_mesh under private names."""
    modules = {}
    for name, rel in (('orig_principled', 'hktex_splatting/training/principled.py'),
                      ('orig_learned_lighting', 'hktex_splatting/training/learned_lighting.py'),
                      ('orig_reference_mesh', 'hktex_splatting/rendering/reference_mesh.py')):
        spec = importlib.util.spec_from_file_location(name, Path(root)/rel)
        module = importlib.util.module_from_spec(spec); sys.modules[name] = module; spec.loader.exec_module(module)
        modules[name] = module
    return modules


@contextlib.contextmanager
def original_bound(orig):
    """Function-level imports of hktex_splatting.training.{principled,learned_lighting} resolve to the originals."""
    keys = ('hktex_splatting.training.principled', 'hktex_splatting.training.learned_lighting')
    saved = {k: sys.modules.get(k) for k in keys}
    sys.modules[keys[0]], sys.modules[keys[1]] = orig['orig_principled'], orig['orig_learned_lighting']
    try:
        yield
    finally:
        for k, v in saved.items():
            sys.modules[k] = v


def check_identity(root, device):
    from hktex_splatting.training import learned_lighting as mine
    from hktex_splatting.rendering.reference_mesh import shade_batch
    orig = load_original(root)
    out = {}
    # principled_radiance, scalar material.
    g = torch.Generator().manual_seed(7)
    N, L = 4096, 2
    normal = F.normalize(rand(g, N, 3, dtype=torch.float32, device=device)-.5, dim=-1)
    args = [rand(g, N, 3, dtype=torch.float32, device=device), normal,
            rand(g, N, 3, dtype=torch.float32, device=device)-.5, .3*rand(g, N, 9, dtype=torch.float32, device=device),
            rand(g, N, 9, 3, dtype=torch.float32, device=device),
            F.normalize(rand(g, N, L, 3, dtype=torch.float32, device=device)-.5, dim=-1),
            2*rand(g, N, L, 3, dtype=torch.float32, device=device), (rand(g, N, L, dtype=torch.float32, device=device) > .3).float(),
            torch.tensor(.31, device=device), torch.tensor(.6, device=device), torch.tensor(.45, device=device)]
    for diffuse in ('burley', 'lambert'):
        results = []
        for fn in (P.principled_radiance, orig['orig_principled'].principled_radiance):
            leaves = [a.clone().requires_grad_(a.is_floating_point() and i != 1 and i != 7) for i, a in enumerate(args)]
            y = fn(*leaves, diffuse=diffuse)
            grads = torch.autograd.grad(y.square().sum(), [x for x in leaves if x.requires_grad])
            results.append((y.detach(), grads))
        out['principled_radiance_'+diffuse] = dict(forward_identical=bool(torch.equal(results[0][0], results[1][0])),
                                                   grad_identical=all(torch.equal(a, b) for a, b in zip(results[0][1], results[1][1])))
    # LearnedLighting + shade_batch: principled (global material) and lambert, with learned geometry.
    for material in ('principled', 'lambert'):
        built = []
        for module in (mine, orig['orig_learned_lighting']):
            torch.manual_seed(5)
            lighting = module.LearnedLighting(['a', 'b'], [1, 2]).to(device)
            with torch.no_grad():
                lighting.sky.add_(.1*torch.randn_like(lighting.sky)); lighting.log_lights.add_(.3*torch.randn_like(lighting.log_lights))
            lighting.enable_geometry([['directional'], ['point', 'directional']], [[[.3, 1., .2]], [[0, 0, 0], [.1, 1., -.3]]],
                                     [[[0, 0, 0]], [[.5, 2., .5], [0, 0, 0]]], scale=1.)
            if material == 'principled':
                lighting.enable_material(roughness=.3, metallic=.4, specular=.6)
            built.append((module, lighting))
        torch.manual_seed(6)
        data = dict(shading_basis=torch.rand(N, 11, device=device), preset_index=torch.randint(0, 2, (N,), device=device),
                    surface_position=torch.randn(N, 3, device=device), surface_normal=F.normalize(torch.randn(N, 3, device=device), dim=-1),
                    light_visibility=(torch.rand(N, 2, device=device) > .3).float(), surface_view=torch.randn(N, 3, device=device))
        albedo = torch.rand(N, 3, device=device, requires_grad=True)
        settings = dict(mode='precomputed', learn=True, material=material)
        results = []
        for (module, lighting), shade, ctx in ((built[0], shade_batch, contextlib.nullcontext()),
                                               (built[1], orig['orig_reference_mesh'].shade_batch, original_bound(orig))):
            with ctx:
                module.activate(lighting)
                y = shade(albedo, data, settings)
                params = [p for p in lighting.parameters() if p.requires_grad]
                grads = torch.autograd.grad(y.square().sum(), [albedo, *params], allow_unused=True)
            results.append((y.detach(), grads))
        out['shade_batch_'+material] = dict(
            forward_identical=bool(torch.equal(results[0][0], results[1][0])),
            grad_identical=all((a is None and b is None) or torch.equal(a, b) for a, b in zip(results[0][1], results[1][1])))
    return out


# ------------------------------------------------------------------------------------------------- recovery
def sphere_rows(n, device, seed=0):
    """Rows on a unit sphere seen from 24 cameras on a sphere of radius 4: position, normal, view (to camera)."""
    g = torch.Generator(device='cpu').manual_seed(seed)
    cams = F.normalize(torch.randn(24, 3, generator=g, dtype=torch.float64), dim=-1)*4
    normal = F.normalize(torch.randn(n, 3, generator=g, dtype=torch.float64), dim=-1)
    cam = cams[torch.randint(0, 24, (n,), generator=g)]
    view = cam-normal
    keep = (F.normalize(view, dim=-1)*normal).sum(-1) > .05
    return normal[keep].to(device), view[keep].to(device)


def check_recovery(device, steps=1500, h=32):
    torch.manual_seed(0)
    normal, view = sphere_rows(60000, device)
    N = len(normal)
    dtype = torch.float32
    pre = P.EnvPrefilter(h, 2*h, device=device, dtype=dtype)
    true_env = test_map(h, 2*h, dtype=dtype, device=device)
    # Spatially varying material: roughness 0.05..0.45, metallic in {0.2..1}, specular 0.5; base colour known.
    u = normal[:, 0].to(dtype)
    rough = (.25+.2*torch.sin(3*u)).to(dtype)
    metal = (.6+.4*torch.cos(2*normal[:, 2])).clamp(0, 1).to(dtype)
    spec = torch.full((N,), .5, dtype=dtype, device=device)
    base = (.3+.4*torch.stack([normal[:, 1].abs(), normal[:, 0].abs(), normal[:, 2].abs()], -1)).to(dtype)
    # Unshadowed PRT transfer incl. 1/pi: T_k = A_l Y_k(n), A = (1, 2/3, 1/4) per band.
    bands = torch.tensor([1.]+[2/3]*3+[1/4]*5, dtype=torch.float64, device=device)
    transfer = (P.sh_basis(normal)*bands).to(dtype)
    index = torch.zeros(N, dtype=torch.long, device=device)
    zero = lambda *s: torch.zeros(*s, dtype=dtype, device=device)  # noqa: E731

    def render(maps, r, m, s, rows=slice(None)):
        pyr = pre.pyramid(maps)
        return P.principled_radiance(base[rows], normal[rows].to(dtype), view[rows].to(dtype), transfer[rows],
                                     P.env_to_sh(maps)[index[rows]], zero(len(index[rows]), 0, 3), zero(len(index[rows]), 0, 3),
                                     zero(len(index[rows]), 0), r, m, s,
                                     environment=lambda d, rr: pre.sample(pyr, index[rows], d, rr))
    with torch.no_grad():
        target = render(true_env, rough, metal, spec)
    logit = lambda x: torch.log(x/(1-x))  # noqa: E731
    out = {}
    for mode in ('env_given_true_material', 'env_and_per_pixel_material'):
        log_env = torch.full_like(true_env, math.log(.5)).requires_grad_(True)
        raw_r = logit(((torch.full((N,), .5, device=device)-.02)/.98).clamp(1e-4, 1-1e-4)).to(dtype).requires_grad_(True)
        raw_m = torch.zeros(N, dtype=dtype, device=device, requires_grad=True)
        params = [log_env]+([raw_r, raw_m] if mode != 'env_given_true_material' else [])
        opt = torch.optim.Adam([dict(params=[log_env], lr=3e-2)]+([dict(params=[raw_r, raw_m], lr=5e-2)] if len(params) > 1 else []))
        started = time.perf_counter()
        for step in range(steps):
            rows = torch.randint(0, N, (16384,), device=device)
            if mode == 'env_given_true_material':
                r, m = rough[rows], metal[rows]
            else:
                r, m = .02+.98*torch.sigmoid(raw_r[rows]), torch.sigmoid(raw_m[rows])
            pred = render(log_env.exp(), r, m, spec[rows], rows)
            loss = (pred-target[rows]).square().mean()+1e-4*((log_env[:, 1:]-log_env[:, :-1]).square().mean()
                                                            + (log_env-log_env.roll(1, 2)).square().mean())
            opt.zero_grad(); loss.backward(); opt.step()
        seconds = time.perf_counter()-started
        with torch.no_grad():
            if mode == 'env_given_true_material':
                r, m = rough, metal
            else:
                r, m = .02+.98*torch.sigmoid(raw_r), torch.sigmoid(raw_m)
            pred = render(log_env.exp(), r, m, spec)
            mse = float((pred.clamp(0, 1)-target.clamp(0, 1)).square().mean())
            _, omega = P.env_grid(h, 2*h, dtype, device)
            wgt = omega[None, ..., None]
            env = log_env.exp()
            # Directions actually seen in reflection (lobe centres) vs the whole sphere.
            refl = F.normalize(2*(normal*F.normalize(view, dim=-1)).sum(-1, keepdim=True)*normal-F.normalize(view, dim=-1), dim=-1)
            row, col = P.env_coordinates(refl, h, 2*h)
            seen = torch.zeros(h, 2*h, dtype=torch.bool, device=device)
            seen[row.round().long().clamp(0, h-1), torch.floor(col+.5).long() % (2*h)] = True
            sw = wgt*seen[None, ..., None]
            row = dict(steps=steps, seconds=seconds, render_psnr_db=-10*math.log10(max(mse, 1e-20)),
                       env_relative_l2_all=float((((env-true_env).square()*wgt).sum()/(true_env.square()*wgt).sum()).sqrt()),
                       env_relative_l2_reflected_texels=float((((env-true_env).square()*sw).sum()/(true_env.square()*sw).sum()).sqrt()),
                       reflected_texel_fraction=float(seen.float().mean()))
            if mode != 'env_given_true_material':
                row.update(roughness_mae=float((r-rough).abs().mean()), metallic_mae=float((m-metal).abs().mean()),
                           roughness_mae_init=float((.5-rough).abs().mean()), metallic_mae_init=float((.5-metal).abs().mean()))
        out[mode] = row
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--original', type=Path, help='Separate pre-change checkout for the identity comparison')
    p.add_argument('--output', type=Path, default=None)
    p.add_argument('--steps', type=int, default=1500)
    p.add_argument('--skip', nargs='*', default=())
    args = p.parse_args(argv)
    if 'identity' not in args.skip and (args.original is None or
            (args.original/'hktex_splatting/training/principled.py').resolve() == Path(P.__file__).resolve()):
        p.error('Provide --original PATH to the pre-change source or use --skip identity')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    report = {}
    for name, fn in (('gradcheck', check_gradients), ('identity', lambda: check_identity(args.original, device)),
                     ('accuracy', lambda: check_accuracy(device)), ('recovery', lambda: check_recovery(device, args.steps))):
        if name in args.skip: continue
        started = time.perf_counter()
        report[name] = fn()
        report[name+'_seconds'] = time.perf_counter()-started
        print(name, json.dumps(report[name], indent=1), flush=True)
    if args.output: args.output.write_text(json.dumps(report, indent=1))
    ok = all(report.get('gradcheck', {'x': True}).values()) and all(
        r['forward_identical'] and r['grad_identical'] for r in report.get('identity', {}).values())
    print('CHECK_ENV_SHADING', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
