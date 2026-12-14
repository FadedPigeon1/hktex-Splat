"""Learned lighting for lit-dataset training (--lighting precomputed --learn-lighting on).

Each training preset p has its own coefficients: 9 sky SH rows (RGB, free sign) and one
non-negative RGB intensity per light (exp-parametrised). Per pixel the shading is

    S = basis[pixel] @ coefficients[preset]          basis = [sky transfer (9), V*cos/pi(/d^2) per light]

which reproduces the precomputed shading exactly when the coefficients equal the preset's
ground truth (splatting_script/relighting/shading_maps.py writes basis and ground truth).

By default light directions/positions stay known (the stored light columns fix them and
their shadows). enable_geometry() makes them learnable too: sun directions and lamp
positions become parameters, the light columns are rebuilt per pixel from the surface
position/normal and the current shadow bits,

    directional:  V * max(0, n.w) / pi            point:  V * max(0, n.w) / (pi d^2),  w = (q - x)/d

and the binary shadow bits V are re-traced from the current estimate every few steps
(refresh_visibility). Gradients reach w and q through the cosine and distance terms; V is
piecewise constant between refreshes. The stored light columns are never used then.

Albedo and lighting share a per-channel scale ambiguity (a*c, L/c); evaluation aligns it.

enable_material() switches to --material principled (hktex_splatting.training.principled):
the field's output is the base colour, global roughness/metallic/specular are learned
(sigmoid-parametrised) and radiance() renders the full diffuse + GGX image; it needs the
light geometry (enable_geometry, trainable or frozen at the truth) and per-row view
directions. Without enable_material nothing changes (forward is the Lambertian shading).
enable_environment() (--env-map HxW) replaces each preset's SH sky by a learned equirect
environment map (log-parametrised radiance, initialised from the current SH sky): glossy
reflections sample its GGX-prefiltered pyramid at the mirror direction (principled.EnvPrefilter),
the diffuse sky uses its order-2 SH projection through the PRT transfer (coefficients() rows 0-8).
enable_material(channels=...) makes roughness/metallic/specular per pixel: the batch row
'material_raw' [N,K] (raw field channels, flag order) passes through the same sigmoid maps as the
globals; channels not listed stay global. Without these calls nothing changes.

One instance per worker process is registered with activate() so shade_batch can reach it
from every forward (native, HKS, verification gates) without threading it through batches.
"""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

_ACTIVE = None
_KINDS = {'directional': 1, 'point': 2}


class _PresetRows(torch.autograd.Function):
    """table[index] over a short leading (preset) axis. Same forward as indexing; the backward
    sums the incoming rows once per preset instead of scatter-adding every row onto the
    same few addresses (thousands of rows, ~3 presets: contended atomics)."""

    @staticmethod
    def forward(ctx, table, index):
        ctx.save_for_backward(index)
        ctx.count = table.shape[0]
        return table[index]

    @staticmethod
    def backward(ctx, grad):
        index, = ctx.saved_tensors
        rows = [(grad*(index == p).view(-1, *([1]*(grad.dim()-1))).to(grad.dtype)).sum(0) for p in range(ctx.count)]
        return torch.stack(rows), None


def preset_rows(table, index):
    """table[index], using the per-preset backward when table requires grad."""
    index = index.long().to(table.device)
    return _PresetRows.apply(table, index) if table.requires_grad else table[index]


def activate(lighting):
    """Set the module-wide learned lighting used by shade_batch."""
    global _ACTIVE
    _ACTIVE = lighting


def active():
    """Return the active learned lighting; raise if none is set."""
    if _ACTIVE is None:
        raise RuntimeError('Batch carries a shading basis but no learned lighting is active')
    return _ACTIVE


class LearnedLighting(torch.nn.Module):
    """Per-preset SH sky and light intensities, with optional light geometry, material and environment map."""
    def __init__(self, presets, light_counts, *, sky_radiance=0.5, light_strength=1.0):
        super().__init__()
        self.presets = list(presets)
        self.light_counts = list(light_counts)
        self.width = 9 + max(self.light_counts)
        sky = torch.zeros(len(self.presets), 9, 3, dtype=torch.float64)
        sky[:, 0] = sky_radiance * math.sqrt(4 * math.pi)  # uniform grey sky of the given radiance
        self.sky = torch.nn.Parameter(sky.float())
        self.log_lights = torch.nn.Parameter(torch.full((len(self.presets), self.width - 9, 3),
                                                        math.log(light_strength)))
        mask = torch.zeros(len(self.presets), self.width - 9, 1)
        for p, count in enumerate(self.light_counts):
            mask[p, :count] = 1
        self.register_buffer('light_mask', mask)
        self.geometry = False
        self.geometry_trainable = True
        self.material = None  # principled settings once enable_material() is called
        self.environment = None  # equirect environment settings once enable_environment() is called
        self.tracer = None  # callable(origins [M,3] float64, light dict) -> visible [M] bool (raw space)
        self.refreshes, self.refresh_seconds, self.refreshed_at = 0, 0., None

    # ------------------------------------------------------------------ coefficients
    def coefficients(self):
        """[P, 9+Lmax, 3]; padded light rows are zero. With an environment map the sky rows are its SH projection."""
        return torch.cat([self.sky_sh(), self.log_lights.exp() * self.light_mask], 1)

    def sky_sh(self):
        """Sky SH [P, 9, 3]: the learned sky, or the environment map projection."""
        if self.environment is None:
            return self.sky
        from hktex_splatting.training.principled import env_to_sh
        return env_to_sh(self.environment_maps())

    # ------------------------------------------------------------------- environment
    def enable_environment(self, height, width, *, threshold=1e-3, floor=1e-3):
        """Learned equirect environment map per preset (Mitsuba envmap convention), radiance = exp(log_env),
        initialised from the current SH sky (clamped to `floor`); the SH sky parameter is frozen."""
        from hktex_splatting.training.principled import EnvPrefilter, env_from_sh
        device = self.sky.device
        with torch.no_grad():
            init = env_from_sh(self.sky.detach().double(), int(height), int(width)).clamp_min(floor).log()
        self.log_env = torch.nn.Parameter(init.to(device, self.sky.dtype))
        self.sky.requires_grad_(False)
        self.prefilter = EnvPrefilter(height, width, threshold=threshold, device=device, dtype=self.log_env.dtype)
        self.environment = dict(height=int(height), width=int(width), threshold=float(threshold), floor=float(floor),
                                levels=len(self.prefilter.alphas), level_roughness=[a**.5 for a in self.prefilter.alphas],
                                prefilter_nonzeros=self.prefilter.nnz, convention='mitsuba envmap, identity to_world')

    def environment_maps(self):
        """[P,H,W,3] learned environment radiance."""
        return self.log_env.exp()

    def environment_prior(self):
        """(smoothness, l2): mean squared neighbour differences of log radiance (rows, wrapped columns) and
        mean squared deviation of log radiance from its per-preset mean."""
        x = self.log_env
        smooth = (x[:, 1:]-x[:, :-1]).square().mean()+(x-x.roll(1, 2)).square().mean()
        return smooth, (x-x.mean((1, 2), keepdim=True)).square().mean()

    # ---------------------------------------------------------------- light geometry
    def enable_geometry(self, kinds, directions, positions, *, scale):
        """Make light directions (directional) and positions (point) learnable.

        kinds[p][l] in {'directional', 'point'}; directions/positions[p][l]: initial
        values in the raw render space of the shading basis (unused entries ignored).
        scale: scene size (bbox diagonal), used to report position errors."""
        P, L = len(self.presets), self.width - 9
        kind = torch.zeros(P, L, dtype=torch.long)
        direction, position = torch.zeros(P, L, 3), torch.zeros(P, L, 3)
        for p in range(P):
            if len(kinds[p]) != self.light_counts[p]:
                raise ValueError('Preset %s: %d light kinds for %d basis lights'
                                 % (self.presets[p], len(kinds[p]), self.light_counts[p]))
            for l, name in enumerate(kinds[p]):
                kind[p, l] = _KINDS[name]
                if name == 'directional':
                    d = torch.as_tensor(np.asarray(directions[p][l], np.float64))
                    direction[p, l] = (d / d.norm()).float()
                else:
                    position[p, l] = torch.as_tensor(np.asarray(positions[p][l], np.float64)).float()
        device = self.sky.device
        self.register_buffer('light_kind', kind.to(device))
        self.light_direction = torch.nn.Parameter(direction.to(device))
        self.light_position = torch.nn.Parameter(position.to(device))
        self.geometry_scale = float(scale)
        self.geometry = True
        self.initial_geometry = self.describe_geometry()

    def light_columns(self, position, normal, visibility, preset_index):
        """[N, Lmax] light basis columns from surface rows (position/normal [N,3], visibility [N,Lmax])."""
        device = position.device  # verification gates evaluate CPU copies of the batch
        p = preset_index.long().to(device)
        kind = self.light_kind.to(device)[p]
        direction = preset_rows(F.normalize(self.light_direction, dim=-1).to(device), p)
        offset = preset_rows(self.light_position.to(device), p) - position[:, None, :]
        distance = offset.norm(dim=-1).clamp_min(1e-12)
        w = torch.where((kind == 1)[..., None], direction, offset / distance[..., None])
        cos = (normal[:, None, :] * w).sum(-1).clamp_min(0)
        falloff = torch.where(kind == 2, distance.reciprocal().square(), torch.ones_like(distance))
        return visibility * cos * falloff * (kind > 0) / math.pi

    def current_lights(self, p):
        """Preset p's lights at the current estimate, in relighting.prt dict form."""
        kind = self.light_kind[p].tolist()
        d = F.normalize(self.light_direction[p].detach(), dim=-1).double().cpu().numpy()
        q = self.light_position[p].detach().double().cpu().numpy()
        return [dict(type='directional', direction=d[l]) if kind[l] == 1 else dict(type='point', position=q[l])
                for l in range(self.light_counts[p])]

    @torch.no_grad()
    def refresh_visibility(self, views):
        """Re-trace the shadow bits of every (camera, preset, light) of a LitViews split."""
        if self.tracer is None or views.light_geometry is None:
            raise RuntimeError('Learned light geometry needs a tracer and attached view geometry')
        started = time.perf_counter()
        P, L, V, R = len(self.presets), self.width - 9, views.camera_count, views.resolution
        g = views.light_geometry
        if views.light_visibility is None:
            views.light_visibility = torch.zeros(V * P, R, R, L, device=g['position'].device)
        vis = views.light_visibility.view(V, P, R * R, L)  # view-major: k = camera*P + preset
        vis.zero_()
        flat = torch.zeros(V * R * R, device=vis.device)
        for p in range(P):
            for l, light in enumerate(self.current_lights(p)):
                flat.zero_()
                flat[g['hit_index']] = torch.as_tensor(self.tracer(g['origin'], light), device=vis.device,
                                                       dtype=flat.dtype)
                vis[:, p, :, l] = flat.view(V, R * R)
        self.refreshes += 1
        self.refresh_seconds += time.perf_counter() - started

    # ---------------------------------------------------------------------- material
    def enable_material(self, *, roughness=.5, metallic=0., specular=.5, diffuse='burley', learn_metallic=True, channels=()):
        """Global principled material: roughness in [ROUGHNESS_MIN, ROUGHNESS_MAX], metallic and
        specular in [0, 1], each sigmoid-parametrised (logit initialised from the given values).
        channels: names (subset of roughness/metallic/specular, flag order) read per pixel from the
        batch's raw material channels instead of the globals."""
        from hktex_splatting.training.principled import ROUGHNESS_MIN, ROUGHNESS_MAX
        def logit(x, lo=0., hi=1.):
            u = min(max((float(x)-lo)/(hi-lo), 1e-3), 1-1e-3)
            return math.log(u/(1-u))
        device = self.sky.device
        self.roughness_logit = torch.nn.Parameter(torch.tensor(logit(roughness, ROUGHNESS_MIN, ROUGHNESS_MAX), device=device))
        self.metallic_logit = torch.nn.Parameter(torch.tensor(logit(metallic), device=device), requires_grad=learn_metallic)
        self.specular_logit = torch.nn.Parameter(torch.tensor(logit(specular), device=device))
        self.material = dict(diffuse=diffuse, learn_metallic=bool(learn_metallic),
                             roughness_range=[ROUGHNESS_MIN, ROUGHNESS_MAX])
        channels = list(channels or ())
        if channels:
            if len(set(channels)) != len(channels) or not set(channels) <= {'roughness', 'metallic', 'specular'}:
                raise ValueError('Material channels must be distinct names from roughness/metallic/specular: %s' % channels)
            self.material['channels'] = channels
        self.initial_material = self.material_values()

    def material_parameters(self):
        """Material logits to optimize (metallic only when learned)."""
        return [self.roughness_logit, self.specular_logit]+([self.metallic_logit] if self.material['learn_metallic'] else [])

    def material_tensors(self, device=None):
        """Global (roughness, metallic, specular) from their logits."""
        from hktex_splatting.training.principled import ROUGHNESS_MIN, ROUGHNESS_MAX
        r, m, s = (t if device is None else t.to(device) for t in (self.roughness_logit, self.metallic_logit, self.specular_logit))
        return ROUGHNESS_MIN+(ROUGHNESS_MAX-ROUGHNESS_MIN)*torch.sigmoid(r), torch.sigmoid(m), torch.sigmoid(s)

    def pixel_material(self, material_raw, device=None):
        """(roughness, metallic, specular): [N] tensors for the per-pixel channels (raw [N,K] in
        material['channels'] order, same sigmoid maps as the globals), global scalars otherwise."""
        from hktex_splatting.training.principled import ROUGHNESS_MIN, ROUGHNESS_MAX
        values = list(self.material_tensors(device))
        channels = self.material.get('channels') or []
        if channels:
            if material_raw is None or material_raw.shape[-1] != len(channels):
                raise RuntimeError('Per-pixel material channels %s need batch material_raw [N,%d]' % (channels, len(channels)))
            raw = material_raw if device is None else material_raw.to(device)
            for j, name in enumerate(channels):
                u = torch.sigmoid(raw[:, j])
                values[('roughness', 'metallic', 'specular').index(name)] = (
                    ROUGHNESS_MIN+(ROUGHNESS_MAX-ROUGHNESS_MIN)*u if name == 'roughness' else u)
        return tuple(values)

    def material_values(self):
        """Global material values as floats."""
        return {key: float(value.detach()) for key, value in zip(('roughness', 'metallic', 'specular'), self.material_tensors())}

    def light_frame(self, position, preset_index):
        """Learned lights per row: unit direction towards each light w [N,Lmax,3] and the
        irradiance at normal incidence E [N,Lmax,3] (intensity, /d^2 for point lights; 0 if padded)."""
        device = position.device
        p = preset_index.long().to(device)
        kind = self.light_kind.to(device)[p]
        direction = preset_rows(F.normalize(self.light_direction, dim=-1).to(device), p)
        offset = preset_rows(self.light_position.to(device), p)-position[:, None, :]
        distance = offset.norm(dim=-1).clamp_min(1e-12)
        w = torch.where((kind == 1)[..., None], direction, offset/distance[..., None])
        falloff = torch.where(kind == 2, distance.reciprocal().square(), torch.ones_like(distance))*(kind > 0)
        intensity = preset_rows((self.log_lights.exp()*self.light_mask).to(device), p)
        return w, intensity*falloff[..., None]

    def radiance(self, base, basis, preset_index, surface, material_raw=None):
        """Principled radiance [N,3] of base colour rows; surface = (position, normal, visibility, view[, sub]);
        sub: optional dict of sub-pixel rays (principled.supersampled_radiance: --shading-spp / --interreflect);
        material_raw [N,K]: raw per-pixel material channels (only with enable_material(channels=...))."""
        from hktex_splatting.training.principled import principled_radiance, supersampled_radiance
        if self.material is None or not self.geometry:
            raise RuntimeError('radiance() needs enable_material() and the light geometry')
        device = base.device
        sub = surface[4] if len(surface) > 4 else None
        position, normal, visibility, view = (s.to(device) for s in surface[:4])
        w, e = self.light_frame(position, preset_index)
        dtype = base.dtype
        environment = environment_rows = None
        if self.environment is None:
            sky = preset_rows(self.sky.to(device), preset_index)
        else:
            # Learned environment: SH projection for the diffuse sky, prefiltered pyramid for glossy reflections.
            from hktex_splatting.training.principled import env_to_sh
            maps = self.environment_maps().to(device, dtype)
            pyramid = self.prefilter.pyramid(maps)
            index = preset_index.long().to(device)
            sky = preset_rows(env_to_sh(maps), index)
            environment = lambda d, roughness: self.prefilter.sample(pyramid, index, d, roughness)  # noqa: E731
            def environment_rows(S):
                rows = index.repeat_interleave(S)
                return lambda d, roughness: self.prefilter.sample(pyramid, rows, d, roughness)
        r, m, s = self.pixel_material(material_raw, device) if self.material.get('channels') else self.material_tensors(device)
        if sub is not None:
            sub = {key: value.to(device) for key, value in sub.items() if value is not None}
            return supersampled_radiance(base, sub, basis[:, :9].to(device, dtype), sky.to(dtype), w.to(dtype), e.to(dtype),
                                         visibility.to(dtype), r.to(dtype), m.to(dtype), s.to(dtype),
                                         diffuse=self.material['diffuse'], environment_rows=environment_rows)
        return principled_radiance(base, normal.to(dtype), view.to(dtype), basis[:, :9].to(device, dtype), sky.to(dtype),
                                   w.to(dtype), e.to(dtype), visibility.to(dtype), r.to(dtype), m.to(dtype), s.to(dtype),
                                   diffuse=self.material['diffuse'], environment=environment)

    @torch.no_grad()
    def view_radiance(self, views, k, base, material_raw=None):
        """Learned principled radiance [R,R,3] (numpy float64) of base colour [R,R,3] on view k
        (material_raw [R,R,K] per-pixel raw material channels, when enabled)."""
        device = self.sky.device
        R = views.resolution
        g, i = views.light_geometry, int(views.camera_index[k])
        basis = torch.as_tensor(views.basis[k], device=device).reshape(-1, views.basis.shape[-1])
        index = torch.full((len(basis),), int(views.preset_index[k]), dtype=torch.long, device=device)
        surface = (g['position'][i].reshape(-1, 3), g['normal'][i].reshape(-1, 3),
                   views.light_visibility[k].reshape(R*R, self.width-9), g['view'][i].reshape(-1, 3))
        if g.get('sub') is not None:
            surface = surface+({key: value[i] for key, value in g['sub'].items()},)
        base = torch.as_tensor(base, device=device, dtype=torch.float32).reshape(-1, 3)
        if material_raw is not None:
            material_raw = torch.as_tensor(material_raw, device=device, dtype=torch.float32).reshape(R*R, -1)
        return self.radiance(base, basis, index, surface, material_raw).reshape(R, R, 3).double().cpu().numpy()

    # ----------------------------------------------------------------------- shading
    def forward(self, basis, preset_index, surface=None):
        """Per-row shading [N, 3]: basis rows dotted with their preset coefficients."""
        if self.geometry:
            if surface is None:
                raise RuntimeError('Learned light geometry needs surface position/normal/visibility rows')
            surface = tuple(s.to(basis.device) for s in surface)
            basis = torch.cat([basis[:, :9], self.light_columns(*surface, preset_index).to(basis)], 1)
        coefficients = self.coefficients().to(basis)
        return torch.einsum('nk,nkc->nc', basis, preset_rows(coefficients, preset_index))

    @torch.no_grad()
    def view_shading(self, views, k):
        """Learned shading S [R,R,3] (numpy float64) for view k of a LitViews split with a basis."""
        device = self.sky.device
        R = views.resolution
        basis = torch.as_tensor(views.basis[k], device=device).reshape(-1, views.basis.shape[-1])
        index = torch.full((len(basis),), int(views.preset_index[k]), dtype=torch.long, device=device)
        surface = None
        if self.geometry:
            g, i = views.light_geometry, int(views.camera_index[k])
            surface = (g['position'][i].reshape(-1, 3), g['normal'][i].reshape(-1, 3),
                       views.light_visibility[k].reshape(R*R, self.width - 9))
        return self(basis, index, surface).reshape(R, R, 3).double().cpu().numpy()

    # ------------------------------------------------------------------------ report
    def describe_geometry(self):
        """Current light geometry per preset, JSON-serialisable."""
        out = {}
        for p, preset in enumerate(self.presets):
            out[preset] = [dict(type=light['type'], **{key: np.asarray(value).tolist() for key, value in light.items()
                                                       if key != 'type'}) for light in self.current_lights(p)]
        return out

    def describe(self):
        """JSON-serialisable summary of the learned lighting and material."""
        coefficients = self.coefficients().detach().cpu().double()
        out = {preset: dict(sky_sh=coefficients[p, :9].tolist(),
                            lights=coefficients[p, 9:9 + count].tolist())
               for p, (preset, count) in enumerate(zip(self.presets, self.light_counts))}
        if self.geometry:
            for preset, lights in self.describe_geometry().items():
                out[preset]['light_geometry'] = lights
        if self.material is not None:
            out['material'] = dict(self.material, learned=self.material_values(), initial=self.initial_material)
        if self.environment is not None:
            maps = self.environment_maps().detach().double().cpu()
            out['environment'] = dict(self.environment, mean_radiance={p: maps[i].mean((0, 1)).tolist()
                                                                        for i, p in enumerate(self.presets)})
        return out
