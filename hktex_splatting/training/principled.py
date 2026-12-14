"""Principled (Disney / Mitsuba 'principled') shading for learned relighting (--material principled).

Pure torch functions, shared by training (LearnedLighting.radiance) and held-out relighting
evaluation (true preset lighting + learned material). Global material: roughness r,
metallic m, specular s (one value per object, as the HKTex authors' principled renders:
heat-kernel texture = base_color, the rest object-wide). Per pixel, all in linear RGB:

    radiance = base*(1-m) * [ k_sky(n.v) * (T @ sky)                         diffuse sky (PRT transfer)
                              + sum_l f_d(l,v) * V_l * max(0,n.l) * E_l / pi ] diffuse lights
             + sum_l D(h) G1(n.l) G1(n.v) F(v.h) / (4 n.v) * V_l * E_l        GGX lights
             + SO(n.v, ao, alpha) * L_sky^alpha(r) * (F0*A(n.v,r) + B(n.v,r))  glossy sky (approx.)

  alpha = r^2 (Mitsuba / Disney), D = GGX, G1 = separable Smith GGX (Mitsuba's G),
  F = Schlick with F0 = lerp(0.08*s, base, m) (Mitsuba uses the exact dielectric Fresnel with
  eta = 2/(1-sqrt(0.08 s))-1, equal at normal incidence; Schlick is the usual approximation).
  E_l: directional irradiance, or point intensity/d^2. V_l: binary shadow bit.
  f_d: 'burley' = Mitsuba's principled diffuse (1-.5Fi)(1-.5Fo) + Rr(Fo+Fi+FoFi(Rr-1)),
       Rr = 2 r (h.l)^2, F* = (1-cos)^5;  'lambert' = 1.

Sky approximations (documented, not exact):
  * k_sky: Burley factor with the incident terms averaged over a cosine-weighted hemisphere,
    E[Fi] = 1/21, E[(h.l)^2] = (1 + 2/3 n.v)/2.
  * Glossy sky: split-sum. The order-2 SH sky is prefiltered with a spherical-Gaussian fit of
    the GGX lobe in reflection space (sharpness 1/(2 alpha^2)), i.e. SH band l is scaled by
    exp(-l^2 alpha^2), and evaluated at the mirror direction r = 2(n.v)n - v (clamped >= 0).
    DFG uses Karis' analytic fit (UE4 mobile EnvBRDFApprox) A, B(n.v, r).
  * Sky visibility of the glossy lobe: Lagarde's specular occlusion from the cosine-weighted
    sky visibility ao = T_0 / Y_0 of the stored PRT transfer:
    SO = clamp((n.v + ao)^(2^(-16 alpha - 1)) - 1 + ao, 0, 1). It is not a traced visibility
    in the reflection direction (no sharp reflected occluders).
No interreflection (direct + sky only, as the GT's max_depth=2 renders), no mirror limit
(roughness >= ROUGHNESS_MIN).
"""
import math

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

ROUGHNESS_MIN, ROUGHNESS_MAX = 0.02, 1.0
SH_C = (0.28209479177387814, 0.4886025119029199, 1.0925484305920792, 0.31539156525252005, 0.5462742152960396)
SH_BAND = (0, 1, 1, 1, 2, 2, 2, 2, 2)


def sh_basis(d):
    """[..., 3] unit directions -> [..., 9] real SH (splatting_script/relighting/sh.py order)."""
    C0, C1, C2, C3, C4 = SH_C
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    return torch.stack([C0*torch.ones_like(x), C1*y, C1*z, C1*x, C2*x*y, C2*y*z, C3*(3*z*z-1), C2*x*z,
                        C4*(x*x-y*y)], -1)


def ggx_masking(cosine, alpha2):
    """Separable Smith G1 for GGX, 2c / (c + sqrt(a2 + (1-a2) c^2)); zero at c = 0."""
    return 2*cosine/(cosine+(alpha2+(1-alpha2)*cosine.square()).sqrt())


def env_brdf_approx(nv, roughness):
    """Karis' analytic split-sum DFG fit: (A, B) with integral ~= F0*A + B. nv [...], roughness scalar."""
    c0 = (-1., -0.0275, -0.572, 0.022)
    c1 = (1., 0.0425, 1.04, -0.04)
    r = [roughness*a+b for a, b in zip(c0, c1)]
    a004 = torch.minimum(r[0]*r[0], torch.exp2(-9.28*nv))*r[0]+r[1]
    return -1.04*a004+r[2], 1.04*a004+r[3]


def _rows(x, trailing=0):
    """Per-pixel material [N] -> [N,1,...] for broadcasting; scalars (0-dim) are returned unchanged,
    so the global-material path runs exactly the original operations."""
    return x if x.dim() == 0 else x.reshape(-1, *([1]*trailing))


def principled_radiance(base, normal, view, sky_transfer, sky, light_w, light_e, visibility,
                        roughness, metallic, specular, *, diffuse='burley', parts=False, environment=None,
                        specular_occlusion=None):
    """Outgoing linear radiance [N,3].

    base [N,3] linear base colour; normal [N,3] unit; view [N,3] towards the camera (any length);
    sky_transfer [N,9] shadowed PRT transfer incl. 1/pi; sky [N,9,3] sky SH per row;
    light_w [N,L,3] unit directions towards the lights; light_e [N,L,3] irradiance at normal
    incidence (0 for padded lights); visibility [N,L]; roughness/metallic/specular: scalar tensors
    (global material) or [N] tensors (per-pixel material). environment: optional callable
    (reflect [N,3], roughness scalar or [N]) -> prefiltered radiance [N,3] (learned/GT environment
    map, EnvPrefilter.sample) replacing the SH glossy-sky lookup; the diffuse sky stays SH/PRT.
    specular_occlusion: optional [N] factor replacing the AO-based specular occlusion (e.g. ones when the
    environment callable already traces the mirror ray against the object)."""
    n = normal
    v = F.normalize(view, dim=-1, eps=1e-12)
    nv = (n*v).sum(-1).clamp(1e-4, 1)  # [N]
    alpha = roughness.square()
    alpha2 = alpha.square()
    # Per-pixel material broadcast views ([N] -> [N,1]); identity for scalars.
    r_l, a2_l, m_c = _rows(roughness, 1), _rows(alpha2, 1), _rows(metallic, 1)
    f0 = torch.lerp((0.08*_rows(specular, 1)).expand_as(base), base, m_c)  # [N,3]
    kd = base*(1-m_c)
    fo = (1-nv).pow(5)

    # Lights.
    nl = (n[:, None, :]*light_w).sum(-1).clamp_min(0)  # [N,L]
    h = F.normalize(light_w+v[:, None, :], dim=-1, eps=1e-12)
    nh = (n[:, None, :]*h).sum(-1).clamp(0, 1)
    vh = (v[:, None, :]*h).sum(-1).clamp(0, 1)
    if diffuse == 'burley':
        fi = (1-nl).pow(5)
        rr = 2*r_l*vh.square()
        fd = (1-.5*fi)*(1-.5*fo[:, None])+rr*(fo[:, None]+fi+fo[:, None]*fi*(rr-1))
    elif diffuse == 'lambert':
        fd = torch.ones_like(nl)
    else:
        raise ValueError('Unknown diffuse model %r' % diffuse)
    distribution = a2_l/(math.pi*(nh.square()*(a2_l-1)+1).square())
    geometric = ggx_masking(nl, a2_l)*ggx_masking(nv, alpha2)[:, None]
    fresnel = f0[:, None, :]+(1-f0[:, None, :])*(1-vh).pow(5)[..., None]  # [N,L,3]
    radiance_in = visibility[..., None]*light_e  # [N,L,3]
    diffuse_lights = kd*((fd*nl/math.pi)[..., None]*radiance_in).sum(1)
    specular_lights = ((distribution*geometric/(4*nv[:, None]))[..., None]*fresnel*radiance_in).sum(1)

    # Sky.
    if diffuse == 'burley':
        rr_sky = roughness*(1+2/3*nv)
        k_sky = (1-.5/21)*(1-.5*fo)+rr_sky*(fo+1/21+fo/21*(rr_sky-1))
    else:
        k_sky = torch.ones_like(nv)
    diffuse_sky = kd*k_sky[:, None]*torch.einsum('nk,nkc->nc', sky_transfer, sky)
    reflect = F.normalize(2*nv[:, None]*n-v, dim=-1, eps=1e-12)
    if environment is None:
        prefiltered = sh_glossy(reflect, roughness, sky, alpha2)
    else:
        prefiltered = environment(reflect, roughness)  # GGX-prefiltered environment map at the mirror direction
    if specular_occlusion is None:
        ao = (sky_transfer[:, 0]/SH_C[0]).clamp(0, 1)
        occlusion = ((nv+ao).pow(torch.exp2(-16*alpha-1))-1+ao).clamp(0, 1)
    else:
        occlusion = specular_occlusion
    a, b = env_brdf_approx(nv, roughness)
    specular_sky = occlusion[:, None]*prefiltered*(f0*a[:, None]+b[:, None])
    total = diffuse_sky+diffuse_lights+specular_lights+specular_sky
    if parts:
        return total, dict(diffuse_sky=diffuse_sky, diffuse_lights=diffuse_lights,
                           specular_lights=specular_lights, specular_sky=specular_sky)
    return total


def sh_glossy(reflect, roughness, sky, alpha2=None):
    """Glossy SH-sky lookup [N,3] at mirror directions [N,3]: per band exp(-l^2 alpha^2), alpha = roughness^2
    (alpha2 = roughness^4 when the caller already has it, keeping its autograd graph)."""
    bands = torch.as_tensor(SH_BAND, dtype=reflect.dtype, device=reflect.device)
    if alpha2 is None:
        alpha2 = roughness.square().square()
    lobe = torch.exp(-bands.square()*_rows(alpha2, 1))  # exp(-l^2 alpha^2), alpha2 = alpha^2
    return torch.einsum('nk,nkc->nc', sh_basis(reflect)*lobe, sky).clamp_min(0)


SUB_KEYS = ('normal', 'view', 'weight', 'blocked', 'normal2', 'view2')


def supersampled_radiance(base, sub, sky_transfer, sky, light_w, light_e, visibility, roughness, metallic, specular,
                          *, diffuse='burley', environment=None, environment_rows=None):
    """Coverage-weighted sum of principled radiance over S sub-pixel rays per row (premultiplied, like the
    area-downsampled targets). Material, base colour, lights, visibility and the diffuse transfer stay per pixel.

    sub: dict normal/view [N,S,3], weight [N,S] (1/S where the sub-ray hits the mesh, else 0); optional
    blocked [N,S] (the mirror ray hits the object) with normal2/view2 [N,S,3] at that hit. Blocked lobes see
    the hit point's own glossy reflection (same material, environment there: one extra bounce) instead of
    the environment, and the trace replaces the AO specular occlusion. environment_rows(index_repeat) ->
    callable (reflect, roughness) for the N*S rows (None: the SH sky)."""
    N, S = sub['weight'].shape
    dtype = base.dtype
    def rep(x): return x if x.dim() == 0 else x.repeat_interleave(S, 0)
    base_s, transfer_s, sky_s, w_s, e_s, vis_s = (rep(t) for t in (base, sky_transfer, sky, light_w, light_e, visibility))
    r_s, m_s, s_s = (rep(t) for t in (roughness, metallic, specular))
    n = F.normalize(sub['normal'].reshape(N*S, 3).to(dtype), dim=-1, eps=1e-12)
    v = sub['view'].reshape(N*S, 3).to(dtype)
    env = environment_rows(S) if environment_rows is not None else environment
    occlusion = None
    if sub.get('blocked') is not None:
        lookup = env if env is not None else (lambda d, rough: sh_glossy(d, rough, sky_s))
        n2 = F.normalize(sub['normal2'].reshape(N*S, 3).to(dtype), dim=-1, eps=1e-12)
        second = principled_radiance(base_s, n2, sub['view2'].reshape(N*S, 3).to(dtype), transfer_s, sky_s, w_s, e_s,
                                     vis_s, r_s, m_s, s_s, diffuse=diffuse, environment=lookup)
        blocked = sub['blocked'].reshape(N*S, 1).bool()
        env = lambda d, rough: torch.where(blocked, second, lookup(d, rough))  # noqa: E731
        occlusion = torch.ones(N*S, dtype=dtype, device=base.device)
    out = principled_radiance(base_s, n, v, transfer_s, sky_s, w_s, e_s, vis_s, r_s, m_s, s_s,
                              diffuse=diffuse, environment=env, specular_occlusion=occlusion)
    weight = sub['weight'].reshape(N*S, 1).to(dtype)
    return torch.where(weight > 0, out*weight, 0.).view(N, S, 3).sum(1)


def light_frames(lights, position, dtype=None):
    """True lights (relighting.prt.load_preset dicts) -> (w [N,L,3], E [N,L,3]) at raw-space positions [N,3]."""
    ws, es = [], []
    for light in lights:
        if light['type'] == 'directional':
            d = position.new_tensor(light['direction'])
            ws.append((d/d.norm()).expand_as(position))
            es.append(position.new_tensor(light['irradiance']).expand_as(position))
        else:
            offset = position.new_tensor(light['position'])-position
            distance = offset.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            ws.append(offset/distance)
            es.append(position.new_tensor(light['intensity'])/distance.square())
    if not ws:
        empty = position.new_zeros(len(position), 0, 3)
        return empty, empty
    return torch.stack(ws, 1), torch.stack(es, 1)


# ---------------------------------------------------------------------------------------------- environment map
# Equirectangular maps in the Mitsuba 3 envmap convention (splatting_script/relighting/render_lit.py, verified by
# its `check`): texel (row j, col i) of an H x W map is the radiance arriving from
#     theta = pi j/(H-1),  phi = 2 pi ((i+0.5)/W - 0.5),  d = (-sin(theta) sin(phi), cos(theta), sin(theta) cos(phi)),
# +y up, rows vertex-centred (row 0 = +y pole), columns texel-centred (wrap around).
#
# Glossy reflections (--env-map): split-sum, as the SH path, but with a roughness-indexed prefiltered pyramid
# (Karis' prefilter, n = v = r):  L_k(r) = sum_i L(d_i) D_{alpha_k}(r.h_i) max(0, r.d_i) dw_i / sum_i (same weights),
# h_i = normalize(r + d_i), so r.h_i = sqrt((1 + r.d_i)/2).  Level 0 is the map itself (bilinear lookup; its texel
# blur plays the role of alpha_0 = Delta/(2 sqrt 2), Delta = pi/(H-1)); level k >= 1 has alpha_k = alpha_0 2^k
# (up to >= 1), its own coarser grid (texel ~ GGX lobe width / 1.5) and is a fixed sparse linear map of an area-
# downsampled copy of the input, so the pyramid is recomputed (differentiably) from the current map every step.
# Lookup: bilinear in direction on the two levels bracketing log2(alpha/alpha_0), linear in between ("trilinear");
# roughness below the level-0 width uses level 0 (resolution-limited mirror).  Weights below `threshold` x the row
# maximum are dropped and rows renormalised (GGX tail energy beyond ~11 alpha in reflection angle is lost).

def env_grid(h, w, dtype=torch.float64, device=None):
    """Directions [h,w,3] and solid angles [h,w] of an equirect grid (rows vertex-centred, exact sum 4 pi)."""
    theta = torch.arange(h, dtype=torch.float64)*math.pi/(h-1)
    phi = ((torch.arange(w, dtype=torch.float64)+.5)/w-.5)*2*math.pi
    st, ct = torch.sin(theta)[:, None], torch.cos(theta)[:, None]
    d = torch.stack(torch.broadcast_tensors(-st*torch.sin(phi), ct, st*torch.cos(phi)), -1)
    half = math.pi/(h-1)/2
    lo, hi = (theta-half).clamp(0, math.pi), (theta+half).clamp(0, math.pi)
    solid = ((torch.cos(lo)-torch.cos(hi))*2*math.pi/w)[:, None].expand(h, w)
    return d.to(device, dtype), solid.to(device, dtype).contiguous()


def env_coordinates(d, h, w):
    """Continuous (row, col) texel coordinates of unit directions d [...,3] (no gradient: geometry is data)."""
    d = d.detach()
    theta = torch.atan2(torch.sqrt(d[..., 0].square()+d[..., 2].square()), d[..., 1])
    phi = torch.atan2(-d[..., 0], d[..., 2])
    return theta*(h-1)/math.pi, (phi/(2*math.pi)+.5)*w-.5


class _Bilinear(torch.autograd.Function):
    """(1-fr)((1-fc) f[i00] + fc f[i01]) + fr((1-fc) f[i10] + fc f[i11]) over rows of flat [T,C]; the forward is
    the plain gather expression, the backward one index_add of the four weighted corners (no sorted
    index_put accumulation over a small map)."""
    @staticmethod
    def forward(ctx, flat, corners, fr, fc):
        ctx.save_for_backward(corners, fr, fc)
        ctx.rows = flat.shape[0]
        g = [flat[c] for c in corners]
        return (1-fr)*((1-fc)*g[0]+fc*g[1])+fr*((1-fc)*g[2]+fc*g[3])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        corners, fr, fc = ctx.saved_tensors
        weights = ((1-fr)*(1-fc), (1-fr)*fc, fr*(1-fc), fr*fc)
        out = grad.new_zeros(ctx.rows, grad.shape[1])
        out.index_add_(0, corners.reshape(-1), torch.cat([w*grad for w in weights]))
        return out, None, None, None


class _Trilinear(torch.autograd.Function):
    """w_lo*bilinear_lo + w_hi*bilinear_hi from one flat table of all pyramid levels (corners [8,N]); the
    backward is one index_add for the table plus the level-weight gradients (roughness)."""
    @staticmethod
    def forward(ctx, flat, corners, fr0, fc0, fr1, fc1, w_lo, w_hi):
        g = [flat[c] for c in corners]
        lo = (1-fr0)*((1-fc0)*g[0]+fc0*g[1])+fr0*((1-fc0)*g[2]+fc0*g[3])
        hi = (1-fr1)*((1-fc1)*g[4]+fc1*g[5])+fr1*((1-fc1)*g[6]+fc1*g[7])
        ctx.save_for_backward(corners, fr0, fc0, fr1, fc1, w_lo, w_hi, lo, hi)
        ctx.rows = flat.shape[0]
        return w_lo*lo+w_hi*hi

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        corners, fr0, fc0, fr1, fc1, w_lo, w_hi, lo, hi = ctx.saved_tensors
        a, b = w_lo*grad, w_hi*grad
        parts = ((1-fr0)*(1-fc0)*a, (1-fr0)*fc0*a, fr0*(1-fc0)*a, fr0*fc0*a,
                 (1-fr1)*(1-fc1)*b, (1-fr1)*fc1*b, fr1*(1-fc1)*b, fr1*fc1*b)
        table = grad.new_zeros(ctx.rows, grad.shape[1]).index_add_(0, corners.reshape(-1), torch.cat(parts))
        g_lo = (grad*lo).sum(-1, keepdim=True) if ctx.needs_input_grad[6] else None
        g_hi = (grad*hi).sum(-1, keepdim=True) if ctx.needs_input_grad[7] else None
        return table, None, None, None, None, None, g_lo, g_hi


def env_bilinear(maps, index, d):
    """Bilinear lookup of maps [P,h,w,C] at directions d [N,3] of map index[N] -> [N,C] (columns wrap)."""
    P, h, w, C = maps.shape
    row, col = env_coordinates(d, h, w)
    row = row.clamp(0, h-1)
    r0 = row.floor().clamp(max=h-2).long()
    fr = (row-r0).to(maps.dtype)[:, None]
    c0f = col.floor()
    fc = (col-c0f).to(maps.dtype)[:, None]
    c0 = c0f.long() % w
    c1 = (c0+1) % w
    flat = maps.reshape(P*h*w, C)
    base = index.long()*(h*w)
    corners = torch.stack((base+r0*w+c0, base+r0*w+c1, base+(r0+1)*w+c0, base+(r0+1)*w+c1))
    if not flat.requires_grad:
        g = [flat[c] for c in corners]
        return (1-fr)*((1-fc)*g[0]+fc*g[1])+fr*((1-fc)*g[2]+fc*g[3])
    return _Bilinear.apply(flat, corners, fr, fc)


def env_to_sh(maps):
    """Order-2 SH projection [P,9,C] of maps [P,h,w,C] (texel quadrature: radiance * Y_k * solid angle)."""
    P, h, w, C = maps.shape
    d, omega = env_grid(h, w, maps.dtype, maps.device)
    weights = sh_basis(d)*omega[..., None]  # [h,w,9]
    return torch.einsum('hwk,phwc->pkc', weights, maps)


def ggx_prefilter_weight(cos, alpha):
    """Karis prefilter weight of an input direction at cosine `cos` from the lobe centre: D(r.h) max(0, cos)."""
    nh2 = (1+cos).clamp_min(0)/2
    a2 = alpha*alpha
    return a2/(math.pi*(nh2*(a2-1)+1).square())*cos.clamp_min(0)


def _downsample_matrix(h, w, h2, w2, device):
    """Sparse [h2*w2, h*w] area average: each fine texel goes to the coarse texel nearest to its centre."""
    d, omega = env_grid(h, w, torch.float64, device)
    row, col = env_coordinates(d.reshape(-1, 3), h2, w2)
    r = row.round().long().clamp(0, h2-1)
    c = torch.floor(col+.5).long() % w2
    out = r*w2+c
    values = omega.reshape(-1)
    total = torch.zeros(h2*w2, dtype=torch.float64, device=device).index_add_(0, out, values)
    values = values/total[out]
    index = torch.stack([out, torch.arange(h*w, device=device)])
    return torch.sparse_coo_tensor(index, values, (h2*w2, h*w)).coalesce()


def _pyramid_levels(h, w, texel_per_width=1.5):
    """alpha_0 and per level k >= 1: (alpha_k, hk, wk, hin, win) = output grid and (downsampled) input grid."""
    alpha0 = math.pi/(h-1)/(2*math.sqrt(2))
    alphas, levels = [alpha0], []
    while alphas[-1] < 1:
        alphas.append(alphas[-1]*2)
        sigma = math.sqrt(2)*alphas[-1]  # reflection-space lobe width (small-angle)
        hk = int(min(h, max(4, math.ceil(texel_per_width*math.pi/sigma)+1)))
        hin = int(min(h, max(hk, math.ceil(1.2*hk))))
        levels.append((alphas[-1], hk, max(4, round(hk*w/h)), hin, w if hin == h else max(4, round(hin*w/h))))
    return alpha0, alphas, levels


def _filter_chunks(alpha, hk, wk, hin, win, threshold, chunk, device):
    """Yield (first row, dense normalised prefilter rows [c, hin*win] float64) of one level."""
    out_d, _ = env_grid(hk, wk, torch.float64, device)
    in_d, in_w = env_grid(hin, win, torch.float64, device)
    out_d, in_d, in_w = out_d.reshape(-1, 3), in_d.reshape(-1, 3), in_w.reshape(-1)
    for start in range(0, len(out_d), chunk):
        weight = ggx_prefilter_weight(out_d[start:start+chunk]@in_d.T, alpha)*in_w
        weight = torch.where(weight >= threshold*weight.amax(1, keepdim=True), weight, 0.)
        yield start, weight/weight.sum(1, keepdim=True)


class _SparseMap(torch.autograd.Function):
    """matrix @ x for a fixed sparse matrix (same forward as torch.sparse.mm); backward = transpose @ grad."""
    @staticmethod
    def forward(ctx, matrix, transpose, x):
        ctx.transpose = transpose
        return torch.sparse.mm(matrix, x)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return None, None, torch.sparse.mm(ctx.transpose, grad.contiguous())


class EnvPrefilter:
    """Roughness-indexed GGX prefilter pyramid of h x w equirect maps (see the section comment above).

    Precomputed sparse linear maps per level (built once, float64 on `device`, then cast), so
    pyramid(maps) is cheap and differentiable; sample() is the trilinear lookup."""

    def __init__(self, h, w, *, threshold=1e-3, device=None, dtype=torch.float32, chunk=1024, build=True):
        self.h, self.w, self.threshold = int(h), int(w), float(threshold)
        self.alpha0, self.alphas, grids = _pyramid_levels(self.h, self.w)
        self.levels = []  # [alpha, hk, wk, down [hin*win, h*w] or None, filter [hk*wk, hin*win]]
        for alpha, hk, wk, hin, win in (grids if build else ()):
            down = None if hin == h else _downsample_matrix(h, w, hin, win, device)
            rows, cols, vals = [], [], []
            for start, weight in _filter_chunks(alpha, hk, wk, hin, win, self.threshold, chunk, device):
                r, c = weight.nonzero(as_tuple=True)
                rows.append(r+start); cols.append(c); vals.append(weight[r, c])
            filt = torch.sparse_coo_tensor(torch.stack([torch.cat(rows), torch.cat(cols)]), torch.cat(vals),
                                           (hk*wk, hin*win)).coalesce()
            self.levels.append([alpha, hk, wk, down, filt])
        self.nnz = sum(int(l[4]._nnz())+(0 if l[3] is None else int(l[3]._nnz())) for l in self.levels)
        self.to(device, dtype)

    def to(self, device, dtype):
        """Move the prefilter to device/dtype and rebuild its CSR operators."""
        self.device, self.dtype = torch.device(device) if device is not None else torch.device('cpu'), dtype
        self._csr = []
        for level in self.levels:
            level[3] = None if level[3] is None else level[3].to(self.device, dtype)
            level[4] = level[4].to(self.device, dtype)
            # Fixed sparse maps and their transposes as CSR, built once (cuSPARSE SpMM both ways; a COO
            # product re-validates and transposes on every call).
            csr = lambda m: None if m is None else (m.coalesce().to_sparse_csr(), m.t().coalesce().to_sparse_csr())  # noqa: E731
            self._csr.append((csr(level[3]), csr(level[4])))
        return self

    def pyramid(self, maps):
        """[maps, level1, ...]: each [P,hk,wk,C], differentiable (sparse matmuls) in maps [P,h,w,C]."""
        P, h, w, C = maps.shape
        if (h, w) != (self.h, self.w):
            raise ValueError('Environment map is %dx%d, prefilter built for %dx%d' % (h, w, self.h, self.w))
        if maps.dtype != self.dtype or maps.device != self.device:
            self.to(maps.device, maps.dtype)
        x = maps.permute(1, 2, 0, 3).reshape(h*w, P*C)
        out = [maps]
        for (alpha, hk, wk, _, _), (down, filt) in zip(self.levels, self._csr):
            y = _SparseMap.apply(*filt, x if down is None else _SparseMap.apply(*down, x))
            out.append(y.reshape(hk, wk, P, C).permute(2, 0, 1, 3))
        return out

    def level_coordinate(self, roughness):
        """Continuous pyramid level log2(alpha/alpha0), clamped to [0, K-1]; alpha = roughness^2."""
        return torch.log2(roughness.square()/self.alpha0).clamp(0, len(self.alphas)-1)

    def sample(self, pyramid, index, d, roughness):
        """Prefiltered radiance [N,C] at directions d [N,3] for map index [N] and roughness (scalar or [N]):
        bilinear on the two levels bracketing the level coordinate t, weights (1-|t-k|)_+ (all other levels
        weigh 0). One gather from all levels at once; same values as summing every level's weighted lookup."""
        t = self.level_coordinate(roughness)
        K = len(pyramid)
        P, C = pyramid[0].shape[0], pyramid[0].shape[-1]
        device = d.device
        tt = t.expand(len(d)) if t.dim() == 0 else t
        lo = tt.detach().floor().clamp(0, K-1)
        hi = (lo+1).clamp(max=K-1)
        w_lo = (1-(tt-lo).abs()).clamp_min(0)
        w_hi = torch.where(hi > lo, (1-(tt-(lo+1)).abs()).clamp_min(0), torch.zeros_like(tt))
        sizes = torch.tensor([[level.shape[1], level.shape[2]] for level in pyramid], device=device)
        offsets = torch.tensor([0]+[level.shape[0]*level.shape[1]*level.shape[2] for level in pyramid[:-1]],
                               device=device).cumsum(0)
        flat = torch.cat([level.reshape(-1, C) for level in pyramid])
        theta = torch.atan2(torch.sqrt(d.detach()[..., 0].square()+d.detach()[..., 2].square()), d.detach()[..., 1])
        phi = torch.atan2(-d.detach()[..., 0], d.detach()[..., 2])
        corners, fractions = [], []
        for level in (lo.long(), hi.long()):
            h, w = sizes[level, 0], sizes[level, 1]
            row = (theta*(h-1)/math.pi).clamp(min=0)
            row = torch.minimum(row, (h-1).to(row.dtype))
            col = (phi/(2*math.pi)+.5)*w-.5
            r0 = torch.minimum(row.floor(), (h-2).to(row.dtype)).long()
            fr = (row-r0).to(flat.dtype)[:, None]
            c0f = col.floor()
            fc = (col-c0f).to(flat.dtype)[:, None]
            c0 = c0f.long() % w
            c1 = (c0+1) % w
            base = offsets[level]+index.long()*(h*w)
            corners += [base+r0*w+c0, base+r0*w+c1, base+(r0+1)*w+c0, base+(r0+1)*w+c1]
            fractions += [fr, fc]
        return _Trilinear.apply(flat, torch.stack(corners), *fractions, _rows(w_lo, 1), _rows(w_hi, 1))


@torch.no_grad()
def static_pyramid(maps, h, w=None, *, threshold=1e-3, chunk=512):
    """Pyramid of a fixed map (e.g. a ground-truth envmap) on an h x w prefilter grid: same construction as
    EnvPrefilter, applied level by level with dense row chunks (no matrices kept). The input is area-
    downsampled to h x w first when larger. Returns (sampler with .sample, pyramid)."""
    P, h0, w0, C = maps.shape
    w = w or 2*h
    if h > h0 or w > w0:
        # A scatter from coarse texels leaves holes when enlarging the grid.
        directions = env_grid(h, w, maps.dtype, maps.device)[0].reshape(-1, 3)
        index = torch.arange(P, device=maps.device).repeat_interleave(h*w)
        maps = env_bilinear(maps, index, directions.repeat(P, 1)).reshape(P, h, w, C)
    elif (h0, w0) != (h, w):
        down = _downsample_matrix(h0, w0, h, w, maps.device).to(maps.dtype)
        maps = torch.sparse.mm(down, maps.permute(1, 2, 0, 3).reshape(h0*w0, P*C)).reshape(h, w, P, C).permute(2, 0, 1, 3)
    maps = maps.contiguous()
    sampler = EnvPrefilter(h, w, threshold=threshold, device=maps.device, dtype=maps.dtype, build=False)
    x = maps.permute(1, 2, 0, 3).reshape(h*w, P*C)
    pyramid = [maps]
    for alpha, hk, wk, hin, win in _pyramid_levels(h, w)[2]:
        xin = x if hin == h else torch.sparse.mm(_downsample_matrix(h, w, hin, win, maps.device).to(x.dtype), x)
        rows = [weight.to(x.dtype)@xin for _, weight in _filter_chunks(alpha, hk, wk, hin, win, threshold, chunk, maps.device)]
        pyramid.append(torch.cat(rows).reshape(hk, wk, P, C).permute(2, 0, 1, 3))
    return sampler, pyramid


def env_from_sh(sky, h, w):
    """Radiance maps [P,h,w,3] of SH skies [P,9,3] on the equirect grid."""
    d, _ = env_grid(h, w, sky.dtype, sky.device)
    return torch.einsum('hwk,pkc->phwc', sh_basis(d), sky)
