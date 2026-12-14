"""Self-test of the principled shading (--material principled); GPU node (needs torch).

1. gradcheck (float64) of principled_radiance w.r.t. every input, both diffuse models, and of
   LearnedLighting.radiance w.r.t. all learned parameters (sky, intensities, light geometry, material logits).
2. Direct GGX lights equal reference_mesh.shade_material's analytic GGX highlight (albedo 0).
3. Glossy sky split-sum approximation vs a GGX importance-sampled Monte Carlo reference
   (unoccluded SH sky, ao = 1): relative error per roughness.
4. Lambert identity: this copy's LearnedLighting.forward / shade_batch equal the original
   repository's on random batches (with and without learned geometry), bit for bit.

    python -B -m splatting_script.relighting.check_principled [--original /path/to/hktex] [--output report.json]
"""
import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from hktex_splatting.training.principled import principled_radiance, sh_basis, ggx_masking


def random_inputs(n=5, lights=2, seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.rand(*s, generator=g, dtype=dtype)  # noqa: E731
    normal = F.normalize(torch.tensor([0., 1., 0.], dtype=dtype)+.4*(r(n, 3)-.5), dim=-1)
    view = torch.tensor([0., 1., .8], dtype=dtype)+.5*(r(n, 3)-.5)
    w = F.normalize(torch.tensor([.3, 1., .2], dtype=dtype)+.6*(r(n, lights, 3)-.5), dim=-1)
    return dict(base=.1+.8*r(n, 3), normal=normal, view=view, sky_transfer=.2*r(n, 9),
                sky=.3*r(n, 9, 3)+torch.tensor([.5]+[0.]*8, dtype=dtype)[None, :, None], light_w=w,
                light_e=1+2*r(n, lights, 3), visibility=(r(n, lights) > .2).to(dtype),
                roughness=torch.tensor(.35, dtype=dtype), metallic=torch.tensor(.3, dtype=dtype),
                specular=torch.tensor(.6, dtype=dtype))


def check_gradients():
    out = {}
    names = ['base', 'view', 'sky_transfer', 'sky', 'light_w', 'light_e', 'roughness', 'metallic', 'specular']
    for diffuse in ('burley', 'lambert'):
        inputs = random_inputs()
        args = [inputs[k].clone().requires_grad_(k in names) for k in
                ('base', 'normal', 'view', 'sky_transfer', 'sky', 'light_w', 'light_e', 'visibility',
                 'roughness', 'metallic', 'specular')]
        fn = lambda *a: principled_radiance(*a, diffuse=diffuse)  # noqa: E731
        out['principled_radiance_'+diffuse] = bool(torch.autograd.gradcheck(fn, args, eps=1e-6, atol=1e-6, rtol=1e-4))
    # Module: every learned parameter.
    from hktex_splatting.training.learned_lighting import LearnedLighting
    lighting = LearnedLighting(['a', 'b'], [1, 2])
    lighting.enable_geometry([['directional'], ['directional', 'point']],
                             [[[.3, 1., .2]], [[.1, 1., -.3], [0, 0, 0]]], [[[0, 0, 0]], [[0, 0, 0], [.5, 2., .5]]], scale=1.)
    lighting.enable_material(roughness=.4, metallic=.2, specular=.5)
    lighting = lighting.double()
    with torch.no_grad():
        lighting.sky.add_(.1*torch.randn_like(lighting.sky))
        lighting.log_lights.add_(.2*torch.randn_like(lighting.log_lights))
    inputs = random_inputs(n=6, lights=2, seed=1)
    preset = torch.tensor([0, 1, 1, 0, 1, 1])
    basis = torch.cat([inputs['sky_transfer'], torch.zeros(6, 2, dtype=torch.float64)], 1)
    position = .2*torch.randn(6, 3, dtype=torch.float64)
    params = [lighting.sky, lighting.log_lights, lighting.light_direction, lighting.light_position,
              lighting.roughness_logit, lighting.metallic_logit, lighting.specular_logit]
    base = inputs['base'].clone().requires_grad_(True)

    from torch.func import functional_call
    keys = ['sky', 'log_lights', 'light_direction', 'light_position', 'roughness_logit', 'metallic_logit', 'specular_logit']

    class Wrap(torch.nn.Module):
        def __init__(self, inner):
            super().__init__(); self.inner = inner
        def forward(self, b):
            return self.inner.radiance(b, basis, preset, (position, inputs['normal'], inputs['visibility'], inputs['view']))
    wrap = Wrap(lighting)
    values = [p.detach().clone().requires_grad_(True) for p in params]
    g = lambda b, *v: functional_call(wrap, {'inner.'+k: x for k, x in zip(keys, v)}, (b,))  # noqa: E731
    out['learned_lighting_radiance_all_parameters'] = bool(torch.autograd.gradcheck(
        g, [base, *values], eps=1e-6, atol=1e-6, rtol=1e-4))
    return out


def check_direct_against_shade_material():
    from hktex_splatting.rendering.reference_mesh import shade_material
    inputs = random_inputs(n=64, lights=1, seed=2)
    n, v = inputs['normal'], inputs['view']
    direction = (.3, .8, .6)
    out = {}
    for roughness in (.2, .35, .7):
        for f0 in (.04, .5):
            ref = shade_material(torch.zeros(64, 3, dtype=torch.float64), n, v, mode='ggx', direction=direction, ambient=0.,
                                 intensity=1., roughness=roughness, specular=f0, backend='torch')
            w = F.normalize(torch.tensor(direction, dtype=torch.float64), dim=0).expand(64, 1, 3)
            _, parts = principled_radiance(torch.zeros(64, 3, dtype=torch.float64), n, v, torch.zeros(64, 9, dtype=torch.float64),
                torch.zeros(64, 9, 3, dtype=torch.float64), w, torch.ones(64, 1, 3, dtype=torch.float64),
                torch.ones(64, 1, dtype=torch.float64), torch.tensor(roughness, dtype=torch.float64),
                torch.tensor(0., dtype=torch.float64), torch.tensor(f0/.08, dtype=torch.float64), parts=True)
            out['r%.2f_f0_%.2f_max_abs_diff' % (roughness, f0)] = float((parts['specular_lights']-ref).abs().max())
    return out


def mc_glossy_sky(n, v, sky, roughness, f0, samples=1 << 20, seed=0):
    """GGX importance-sampled MC of int f_spec L(l) cos dl (no occlusion), per row of n [N,3]."""
    g = torch.Generator(device=n.device).manual_seed(seed)
    alpha2 = roughness**4
    out = []
    for i in range(len(n)):
        u1, u2 = torch.rand(samples, generator=g, device=n.device, dtype=n.dtype), torch.rand(samples, generator=g, device=n.device, dtype=n.dtype)
        cos_h = torch.sqrt((1-u1)/(1+(alpha2-1)*u1)); sin_h = (1-cos_h**2).clamp_min(0).sqrt(); phi = 2*math.pi*u2
        ni = n[i]
        t = F.normalize(torch.linalg.cross(ni, torch.tensor([1., 0, 0], dtype=n.dtype, device=n.device) if abs(float(ni[0])) < .9
                                           else torch.tensor([0, 1., 0], dtype=n.dtype, device=n.device)), dim=0)
        b = torch.linalg.cross(ni, t)
        h = sin_h[:, None]*torch.cos(phi)[:, None]*t+sin_h[:, None]*torch.sin(phi)[:, None]*b+cos_h[:, None]*ni
        vi = F.normalize(v[i], dim=0)
        vh = (h*vi).sum(-1)
        l = 2*vh[:, None]*h-vi
        nl, nv, nh = (l*ni).sum(-1), float((vi*ni).sum()), cos_h
        ok = (nl > 0) & (vh > 0)
        G = ggx_masking(nl.clamp_min(0), alpha2)*ggx_masking(torch.tensor(nv, dtype=n.dtype), alpha2)
        Fr = f0+(1-f0)*(1-vh.clamp(0, 1))**5
        weight = torch.where(ok, Fr*G*vh/(nh*nv), 0.)  # f cos / pdf
        radiance = sh_basis(l)@sky  # [S,3]
        out.append((weight[:, None]*radiance).mean(0))
    return torch.stack(out)


def check_glossy_sky(device):
    torch.manual_seed(3)
    n = F.normalize(torch.randn(6, 3, dtype=torch.float64, device=device)*.3+torch.tensor([0, 1., 0], dtype=torch.float64, device=device), dim=-1)
    v = F.normalize(n+.5*torch.randn(6, 3, dtype=torch.float64, device=device), dim=-1)
    v = torch.where(((v*n).sum(-1, keepdim=True) > .15), v, n)
    preset = json.loads(Path('experiments/teapot_lit/day/preset.json').read_text())['preset']
    sky = torch.tensor(preset['sky_sh'], dtype=torch.float64, device=device)
    transfer = torch.zeros(6, 9, dtype=torch.float64, device=device); transfer[:, 0] = .28209479177387814  # ao = 1
    out = {}
    for roughness in (.15, .3, .5, .8):
        _, parts = principled_radiance(torch.zeros(6, 3, dtype=torch.float64, device=device), n, v, transfer,
                                       sky.expand(6, 9, 3), torch.zeros(6, 0, 3, dtype=torch.float64, device=device),
                                       torch.zeros(6, 0, 3, dtype=torch.float64, device=device),
                                       torch.zeros(6, 0, dtype=torch.float64, device=device),
                                       torch.tensor(roughness, dtype=torch.float64, device=device),
                                       torch.tensor(0., dtype=torch.float64, device=device),
                                       torch.tensor(.5, dtype=torch.float64, device=device), parts=True)
        ref = mc_glossy_sky(n, v, sky, roughness, .04)
        rel = ((parts['specular_sky']-ref).norm(dim=-1)/ref.norm(dim=-1)).cpu()
        out['roughness_%.2f' % roughness] = dict(mean_relative_error=float(rel.mean()), max_relative_error=float(rel.max()),
                                                 approx_mean_rgb=parts['specular_sky'].mean(0).tolist(), mc_mean_rgb=ref.mean(0).tolist())
    return out


def load_original(root):
    """The original repository's learned_lighting and reference_mesh modules, under private names."""
    modules = {}
    for name, rel in (('orig_learned_lighting', 'hktex_splatting/training/learned_lighting.py'),
                      ('orig_reference_mesh', 'hktex_splatting/rendering/reference_mesh.py')):
        spec = importlib.util.spec_from_file_location(name, Path(root)/rel)
        module = importlib.util.module_from_spec(spec); sys.modules[name] = module; spec.loader.exec_module(module)
        modules[name] = module
    return modules


def check_lambert_identity(original_root, device):
    from hktex_splatting.training import learned_lighting as mine
    from hktex_splatting.rendering.reference_mesh import shade_batch
    orig = load_original(original_root)
    out = {}
    for geometry in (False, True):
        torch.manual_seed(4)
        modules = []
        for module in (mine, orig['orig_learned_lighting']):
            torch.manual_seed(5)
            lighting = module.LearnedLighting(['a', 'b'], [1, 2]).to(device)
            with torch.no_grad():
                lighting.sky.add_(.1*torch.randn_like(lighting.sky)); lighting.log_lights.add_(.3*torch.randn_like(lighting.log_lights))
            if geometry:
                lighting.enable_geometry([['directional'], ['point', 'directional']], [[[.3, 1., .2]], [[0, 0, 0], [.1, 1., -.3]]],
                                         [[[0, 0, 0]], [[.5, 2., .5], [0, 0, 0]]], scale=1.)
            modules.append((module, lighting))
        torch.manual_seed(6)
        N = 4096
        data = dict(shading_basis=torch.rand(N, 11, device=device), preset_index=torch.randint(0, 2, (N,), device=device))
        if geometry:
            data.update(surface_position=torch.randn(N, 3, device=device),
                        surface_normal=F.normalize(torch.randn(N, 3, device=device), dim=-1),
                        light_visibility=(torch.rand(N, 2, device=device) > .3).float())
        albedo = torch.rand(N, 3, device=device, requires_grad=True)
        settings = dict(mode='precomputed', learn=True)
        results = []
        for (module, lighting), shade in ((modules[0], shade_batch), (modules[1], orig['orig_reference_mesh'].shade_batch)):
            module.activate(lighting)
            out_ = shade(albedo, data, settings)
            grad, = torch.autograd.grad(out_.square().sum(), albedo)
            results.append((out_.detach(), grad))
        out['geometry_%s' % geometry] = dict(forward_identical=bool(torch.equal(results[0][0], results[1][0])),
                                             grad_identical=bool(torch.equal(results[0][1], results[1][1])))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--original', type=Path, default=Path('/scratch/user/franciscotorres2124/research/hktex'))
    p.add_argument('--output', type=Path, default=None)
    args = p.parse_args(argv)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    report = dict(gradcheck=check_gradients(), direct_vs_shade_material=check_direct_against_shade_material(),
                  glossy_sky_vs_monte_carlo=check_glossy_sky(device),
                  lambert_identity=check_lambert_identity(args.original, device))
    print(json.dumps(report, indent=1))
    if args.output: args.output.write_text(json.dumps(report, indent=1))
    ok = all(report['gradcheck'].values()) and all(v < 1e-10 for v in report['direct_vs_shade_material'].values()) and \
        all(r['forward_identical'] and r['grad_identical'] for r in report['lambert_identity'].values())
    print('CHECK_PRINCIPLED', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
