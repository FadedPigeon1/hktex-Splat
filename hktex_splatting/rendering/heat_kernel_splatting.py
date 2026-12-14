"""Triangle-supported, tile-based Heat-Kernel Splatting (HKS) and bounded benchmark correctness oracles.

Images are [H, W, C]: C=3 RGB, or 3+K with raw (unclamped) material channels
appended when the model carries them. Footprint tiles read triangle support and corner coefficients directly. Other paths may use a kernel/tile queue.
Main API: DirectTileRenderer, TileSurface, triangle_tile_work, _HybridSplat."""
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from hktex_splatting.rendering.splat_autograd import _Splat


def scope(enabled, name):
    """Profiling context: enabled.stage() for a stage profiler, else record_function when enabled."""
    prefix = 'spectral::' if name in ('source_state', 'spectral_shading', 'triangle_coefficients') else 'support::'
    if hasattr(enabled, 'stage'): return enabled.stage(prefix+name)
    return torch.profiler.record_function(prefix+'direct_tiles_'+name) if enabled else nullcontext()


class TileSurface:
    """Fixed mesh visibility snapshot; includes every foreground pixel once.

    Camera rasterization happens outside this object. Rebuild after changing
    camera, mesh, spectral embedding or visibility. No geometry gradients.
    """
    def __init__(self, faces, embedding, face_ids, bary, tile_size=8):
        ids, b = np.asarray(face_ids), np.asarray(bary)
        if (ids.ndim != 2 or ids.dtype.kind not in 'iu' or
                b.shape != (*ids.shape, 3) or tile_size not in (1, 2, 4, 8, 16) or
                np.any(ids < -1) or np.any(ids >= len(faces))):
            raise ValueError('Invalid visibility snapshot')
        foreground = ids >= 0
        if (not np.isfinite(b[foreground]).all() or
                not np.allclose(b[foreground].sum(-1), 1, atol=2e-6) or
                np.any(b[foreground] < -2e-6)):
            raise ValueError('Invalid visible barycentrics')
        if faces.device != embedding.device or embedding.requires_grad or faces.requires_grad:
            raise ValueError('Expected fixed mesh and embedding on one device')
        self.shape, self.tile_size = ids.shape, tile_size
        self._ids_cpu, self._bary_cpu = ids.copy(), b.copy()
        self._ids_cpu.flags.writeable = self._bary_cpu.flags.writeable = False
        self.faces, self.embedding = faces, embedding
        self._versions = (faces._version, embedding._version)
        self.pixels = torch.as_tensor(np.flatnonzero(foreground), device=embedding.device)
        self.active_ordinals = torch.arange(len(self.pixels), device=embedding.device, dtype=torch.int32)
        fi = torch.as_tensor(ids[foreground].astype(np.int64), device=embedding.device)
        self.vertices = faces[fi].long()
        self.bary = torch.tensor(b[foreground], device=embedding.device, dtype=embedding.dtype)
        self.queries = (embedding[self.vertices]*self.bary[:, :, None]).sum(1).detach()
        h, w = ids.shape
        self.tiles_x = (w+tile_size-1)//tile_size
        self.tile_count = self.tiles_x*((h+tile_size-1)//tile_size)
        self.tiles = (self.pixels//w//tile_size)*self.tiles_x+self.pixels%w//tile_size
        # Kernel/tile work reads a fixed, padded list of visible pixel ordinals.
        # Construct it once from visibility, with no source/triangle support.
        flat_pixels = np.flatnonzero(foreground)
        tile_ids = (flat_pixels//w//tile_size)*self.tiles_x+flat_pixels%w//tile_size
        tile_pixels = np.full((self.tile_count, tile_size**2), -1, np.int32)
        lengths = np.zeros(self.tile_count, np.int32)
        if len(tile_ids):
            order = np.argsort(tile_ids, kind='stable')
            ordered = tile_ids[order]
            first = np.r_[True, ordered[1:] != ordered[:-1]]
            starts = np.maximum.accumulate(np.where(first, np.arange(len(order)), 0))
            tile_pixels[ordered, np.arange(len(order))-starts] = order.astype(np.int32)
            lengths[:] = np.bincount(tile_ids, minlength=self.tile_count)
        self.tile_pixels = torch.as_tensor(tile_pixels, device=embedding.device)
        self.tile_lengths = torch.as_tensor(lengths, device=embedding.device)
        self.active_tile_count = int((lengths > 0).sum())
        self.face_ids = fi
        self.active = torch.bincount(self.tiles, minlength=self.tile_count) > 0
        self._buffer_names = ('vertices', 'bary', 'queries', 'pixels', 'tiles', 'active',
                              'tile_pixels', 'tile_lengths', 'face_ids', 'active_ordinals')
        self._buffers = tuple(getattr(self, name) for name in self._buffer_names)
        self._buffer_versions = tuple(t._version for t in self._buffers)

    def valid(self):
        """True while the mesh, embedding and snapshot buffers are unchanged."""
        return (self._versions == (self.faces._version, self.embedding._version) and
                all(getattr(self, name) is t for name,t in zip(self._buffer_names, self._buffers)) and
                self._buffer_versions == tuple(t._version for t in self._buffers))


@dataclass(frozen=True)
class KernelTileWork:
    """Kernel/tile membership and compact work queue for the full-spectrum oracle."""
    membership: torch.Tensor   # [source,tile]; disconnected screen-space regions
    queue: torch.Tensor        # compact live prefix, padded to source*tile capacity
    count: torch.Tensor        # device scalar; no download for dispatch


@torch.no_grad()
def full_spectrum_work(surface, source_count):
    """Enumerate all active tiles for the benchmark's bounded spectral oracle."""
    membership = surface.active[None, :].expand(source_count, -1).clone()
    flat = membership.flatten()
    queue = torch.full((flat.numel(),), -1, device=flat.device, dtype=torch.int64)
    live = torch.arange(flat.numel(), device=flat.device)[flat]
    queue[:len(live)] = live
    count = flat.sum()
    return KernelTileWork(membership, queue, count)


def _pixel_coefficients(field, state, surface, pixels, kernels):
    """Evaluate independent eager coefficients for the full-spectrum oracle.

    These are selected kernel/pixel records, not a face support table. No
    unique-face enumeration, face CSR, support selector or triangle dispatch.
    """
    vertices = surface.vertices[pixels]
    return field._chunk(vertices, kernels, state.grid_ids, state.grid_weights, state.decay,
                        state.phi, state.normalizer, state.embedding)


def _responses_from_coefficients(heat, metric, bary, eigen):
    h = (heat*bary).sum(-1)
    if not eigen.use_weighting:
        return h
    b0, b1, b2 = bary.unbind(1)
    terms = torch.stack((b0*b0, b1*b1, b2*b2, 2*b0*b1, 2*b0*b2, 2*b1*b2), 1)
    distance = (metric*terms).sum(1).clamp_min(0)
    return h*eigen.heat_weighting.compute(distance[:, None]).flatten()


@torch.no_grad()
def _torch_splat_responses(field, state, surface, work, batch):
    """Bounded eager kernel-major oracle; never the default CUDA execution path."""
    n, t = work.membership.shape
    response = state.phi.new_zeros((len(surface.pixels), n))
    # CPU/eager diagnostics may compact on the host; device primary never does.
    tasks = work.queue[work.queue >= 0]
    for start in range(0, len(tasks), max(1, batch//surface.tile_size**2)):
        task = tasks[start:start+max(1, batch//surface.tile_size**2)]
        pixels = surface.tile_pixels[task % t].long()
        kernels = (task//t)[:, None].expand_as(pixels)
        valid = pixels >= 0
        p, k = pixels[valid], kernels[valid]
        h, metric = _pixel_coefficients(field, state, surface, p, k)
        response[p, k] = _responses_from_coefficients(h, metric, surface.bary[p], field.eigen)
    return response


@dataclass
class TriangleTileWork:
    """Pixel record offsets and optional kernel/tile queue for this forward."""
    support: object
    surface: object
    keys: torch.Tensor
    ranges: torch.Tensor
    count: torch.Tensor
    entries: torch.Tensor
    pixel_offsets: torch.Tensor
    direct_spectral: bool = False
    direct_footprint: bool = False

    @property
    def kernels(self): return self.support.kernels
    @property
    def bary(self): return self.surface.bary
    @property
    def face_ids(self): return self.surface.face_ids


@torch.no_grad()
def triangle_tile_work(support, geometry, surface, backend, patch_tiles,
                       *, direct_spectral=False, direct_footprint=False):
    """Build per-pixel offsets. Direct tile emitters skip the kernel/tile sort."""
    if not support.valid() or not geometry.valid():
        raise ValueError('Stale hybrid support/visibility')
    k, f = support.kernels, support.entry_faces
    torch._assert_async(((k >= 0) & (k < support.source_count)).all(), 'Invalid support kernel ID')
    torch._assert_async(((f[1:] > f[:-1]) | ((f[1:] == f[:-1]) & (k[1:] > k[:-1]))).all(),
                        'Duplicate or unordered kernel/triangle support')
    if direct_spectral or direct_footprint:
        counts = support.counts[surface.face_ids]
        offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        empty = k.new_empty(0)
        return TriangleTileWork(support, surface, empty, empty.reshape(0, 2),
                                k.new_zeros(()), empty, offsets, direct_spectral, direct_footprint)
    # CSR already has ascending faces. One stable kernel/tile key sort is
    # sufficient; sorting kernels first would add redundant per-step work.
    # Coarse faces spanning many tiles retain the vectorized reference expansion.
    # This chooses a scheduling implementation, without capping any support.
    if backend == 'triton' and len(k) and support.tasks <= 8*len(k):
        from hktex_splatting.triton.heat_kernel_splatting import expand_triangle_work
        keys, entries = expand_triangle_work(support, geometry, patch_tiles, surface.tile_count)
    else:
        order = torch.arange(len(k), device=k.device)
        faces = f.long()
        repetitions = geometry.face_counts[faces]
        prefix = repetitions.cumsum(0)-repetitions
        entries = torch.repeat_interleave(order, repetitions, output_size=support.tasks)
        patch = (torch.repeat_interleave(geometry.face_starts[faces]-prefix, repetitions,
                                        output_size=support.tasks)+torch.arange(support.tasks, device=k.device))
        tiles = patch_tiles[patch]
        keys = k[entries].long()*surface.tile_count+tiles
    keys, permutation = keys.sort(stable=True)
    entries = entries[permutation].int()
    capacity = min(len(keys), support.source_count*surface.active_tile_count)
    if backend == 'triton':
        from hktex_splatting.triton.heat_kernel_splatting import group_sorted_triangle_work
        queue, ranges, count = group_sorted_triangle_work(keys, capacity)
    else:
        valid = keys != torch.iinfo(torch.int64).max
        first = valid & torch.cat((valid.new_ones(min(1, len(keys))), keys[1:] != keys[:-1]))
        last = valid & torch.cat((keys[1:] != keys[:-1], valid.new_ones(min(1, len(keys)))))
        groups = first.long().cumsum(0)-1
        queue = torch.full((capacity,), -1, device=k.device, dtype=torch.int64)
        ranges = torch.zeros((capacity, 2), device=k.device, dtype=torch.int32)
        index = torch.arange(len(keys), device=k.device)
        queue[groups[first]] = keys[first]
        ranges[groups[first], 0] = index[first].int()
        ranges[groups[last], 1] = index[last].int()+1
        count = first.sum()
    counts = support.counts[surface.face_ids]
    pixel_offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    return TriangleTileWork(support, surface, queue, ranges, count, entries,
                            pixel_offsets)


def clamp_colour_channels(value, colour_channels=3):
    """Clamp base colour to [0,1] as native HKTex; raw material channels stay unclamped.

    For a plain RGB field (C=3) this is exactly value.clamp(0, 1)."""
    if value.shape[-1] == colour_channels:
        return value.clamp(0, 1)
    return torch.cat((value[..., :colour_channels].clamp(0, 1), value[..., colour_channels:]), -1)


def _hybrid_eager(field, heat, metric, work, inner):
    """Differentiable compact-record oracle with the triangle-reference entry-order ties."""
    g, support, model = work.surface, work.support, field.model
    p, fragments = len(g.pixels), support.fragments
    counts = support.counts[g.face_ids]
    pixels = torch.repeat_interleave(torch.arange(p, device=heat.device), counts, output_size=fragments)
    local = torch.arange(fragments, device=heat.device)-work.pixel_offsets[pixels]
    entries = support.offsets[g.face_ids[pixels]]+local
    response = _responses_from_coefficients(heat[entries], metric[entries], g.bary[pixels], field.eigen)
    keep = torch.ones_like(entries, dtype=torch.bool)
    kernels = support.kernels[entries].long()
    if getattr(work, 'pixel_candidates', None) is not None:
        candidates = work.pixel_candidates
        lo = torch.zeros_like(kernels)
        hi = torch.full_like(lo, candidates.shape[1])
        for _ in range(candidates.shape[1].bit_length()):
            mid = (lo+hi)//2
            right = candidates[pixels, mid.clamp_max(candidates.shape[1]-1)] < kernels
            lo, hi = torch.where(right, mid+1, lo), torch.where(right, hi, mid)
        keep = (lo < candidates.shape[1]) & (candidates[pixels, lo.clamp_max(candidates.shape[1]-1)] == kernels)
    weight = model.kernel_filter_func(response, epsilon=model.thresholds[kernels], sharpness=model.sharpnesses[kernels])
    weight = torch.where(keep, weight, 0.)
    width = max(1, support.maximum)
    lane = torch.arange(width, device=heat.device)[None, :]
    valid = lane < counts[:, None]
    record = work.pixel_offsets[:-1, None]+lane
    re = torch.full((p, width), -1, device=heat.device, dtype=torch.long)
    rw = heat.new_zeros((p, width))
    if fragments:
        rw[valid] = weight[record[valid]]
        re[valid] = torch.where(keep[record[valid]], entries[record[valid]], -1)
    if getattr(work, 'pixel_candidates', None) is not None:
        # Match merge's entry-ID tie key: missing union members must sort
        # after valid zero-weight candidates rather than occupying their slots.
        order = torch.where(re >= 0, re, 2147483647).argsort(dim=1, stable=True)
        re, rw = re.gather(1, order), rw.gather(1, order)
    picked = rw.detach().argsort(dim=1, descending=True, stable=True)[:, :min(inner, width)]
    se, sw = re.gather(1, picked), rw.gather(1, picked)
    channels = model._mean_colour.shape[1]
    colors = heat.new_zeros((*se.shape, channels))
    if len(support.kernels):
        source = support.kernels[se.clamp_min(0)].long()
        colors = model.kernel_colours[source]*((se >= 0) & (sw > 0))[:, :, None]
    rgb = model._mean_colour+(sw[:, :, None]*colors).sum(1)/sw.sum(1, keepdim=True).clamp_min(1)
    rgb = clamp_colour_channels(rgb)
    work.selected_entries, work.selected_weights = se, sw
    work.record_entries = torch.where(keep, entries, -1)
    work.responses = torch.where(keep, response, 0.)
    work.record_weights=weight
    return rgb


class _HybridSplat(_Splat):
    """Run kernel-driven splatting and the fused spectral adjoint."""
    @staticmethod
    def forward(ctx, h, gram, c, b, ep, sh, scene, inner_k, sig, eps, power, runtime):
        from hktex_splatting.triton.heat_kernel_splatting import hybrid_forward
        rgb, se, sw = hybrid_forward(h, gram, c, b, ep, sh, scene, inner_k, sig, eps)
        ctx.save_for_backward(h, gram, c, b, ep, sh, se, sw, scene.kernels, scene.bary, scene.face_ids)
        ctx.recipe = (sig, eps, power)
        ctx.fused_backward = True
        return rgb


def _hybrid_device(heat, metric, colors, base, epsilon, sharpness, work, inner, sigma, distance_eps):
    tensors = (heat, metric, colors, base, epsilon, sharpness)
    if any(t.dtype != torch.float32 for t in tensors):
        raise ValueError('Hybrid Triton forward/backward requires float32')
    return _HybridSplat.apply(*(t.contiguous() for t in tensors), work, inner, sigma, distance_eps, 1, True)


class DirectTileRenderer:
    """Main triangle-supported, tile-based Heat-Kernel Splatting API.

    Triangle support and coefficients are refreshed every call. Footprint tiles
    read each visible face's support directly. Backward uses the selected entries.
    full_reference is a bounded correctness diagnostic, not a backend; the eager
    reduction is reached with splat_backend='torch'.
    The compatibility value selection='hybrid' selects this HKS implementation.
    Gaussian attenuation here weights intrinsic distances; the primitives are
    spectral heat kernels.
    """
    def __init__(self, field, surface, *, pixel_batch=256,
                 max_bin_bytes=512*1024**2, profile=False, selection='hybrid',
                 splat_backend='auto', max_contributions=16777216,
                 support_cap=0):
        if field.mesh.faces is not surface.faces or field.eigen._iso_embeddings is not surface.embedding:
            raise ValueError('Surface belongs to another field')
        cfg = field.eigen.faiss_index.config
        if cfg.metric != 'l2' or cfg.index_type != 'flat' or cfg.use_float16:
            raise ValueError('Only native float32/64 flat L2 KNN is audited')
        if pixel_batch < 1:
            raise ValueError('pixel_batch must be positive')
        if (selection != 'hybrid' or splat_backend not in ('auto', 'triton', 'torch') or
                max_contributions < 1 or not 0 <= support_cap <= 512):
            raise ValueError('Only hybrid rendering is supported; use the native backend for original HKTex')
        cfg = field.eigen.heat_weighting.config
        if (field.model.cfg.power_diffused_diracs != 1 or
                (field.eigen.use_weighting and (cfg.kernel != 'gaussian' or cfg.normalize))):
            raise ValueError('Kernel splats require audited power=1, unnormalized Gaussian attenuation')
        self.field, self.surface = field, surface
        self._mesh_vertices, self._mesh_version = field.mesh.verts, field.mesh.verts._version
        self.pixel_batch, self.max_bin_bytes, self.profile = pixel_batch, max_bin_bytes, profile
        self.max_contributions, self.support_cap = max_contributions, support_cap
        self.splat_backend = ('triton' if surface.embedding.is_cuda else 'torch') if splat_backend == 'auto' else splat_backend
        self._archive = field.eigen._eigen_vec_knn
        self._archive_version = self._archive._version
        from hktex_splatting.rendering.prepared_geometry import PreparedGeometry
        from hktex_splatting.rendering.resident import ResidentDispatchGeometry
        sample_dispatch = getattr(surface, 'dispatch_geometry', None)
        if sample_dispatch is None:
            fixed = PreparedGeometry(len(field.mesh.faces), surface._ids_cpu, surface._bary_cpu,
                                     surface.embedding.device, surface.tile_size, 'stable')
            self.hybrid_geometry = ResidentDispatchGeometry(fixed)
            self.hybrid_patch_tiles = torch.tensor(fixed._layout.patch_tiles.copy(), device=surface.embedding.device)
        else:
            if sample_dispatch.surface is not surface or not sample_dispatch.valid():
                raise ValueError('Invalid direct sample dispatch')
            self.hybrid_geometry = sample_dispatch
            self.hybrid_patch_tiles = sample_dispatch.patch_tiles
        self._hybrid_patch_version = self.hybrid_patch_tiles._version
        # The field owns the fixed support geometry; per-forward pairs are fresh.
        self.hybrid_support=getattr(field,'kernel_surface_support',None)
        if self.hybrid_support is None:
            raise ValueError('Hybrid rendering needs the field\'s KernelSurfaceSupport (spectral or footprint)')

    def __call__(self, *, diffusion_time=None, trace=False, full_reference=False, contributions=False):
        if contributions and (trace or full_reference):
            raise ValueError('Compact contributions require hybrid rendering without full tracing')
        f, g = self.field, self.surface
        e = f.eigen
        if (not g.valid() or f.mesh.faces is not g.faces or e._iso_embeddings is not g.embedding or
                f.mesh.verts is not self._mesh_vertices or f.mesh.verts._version != self._mesh_version or
                e._eigen_vec_knn is not self._archive or self._archive._version != self._archive_version):
            raise ValueError('Mesh/embedding changed; rebuild TileSurface')
        if full_reference:
            return self._splat(diffusion_time, trace)
        if self.hybrid_patch_tiles._version != self._hybrid_patch_version:
            raise ValueError('Hybrid tile geometry changed; rebuild the snapshot')
        return self._hybrid(diffusion_time, trace, contributions=contributions)

    def _splat(self, diffusion_time, trace):
        f, g = self.field, self.surface
        m, e = f.model, f.eigen
        n, p = m.N_sources, len(g.pixels)
        # Capacity is known from static dimensions before any record allocation.
        # Reject, never truncate. Includes dense response/filter scratch and queue.
        inner = m.cfg.knn_inner_k or n
        estimate = n*p*24+n*g.tile_count*32+p*min(inner, n)*64
        if n*p > self.max_contributions or estimate > self.max_bin_bytes:
            raise MemoryError('Kernel/pixel contributions exceed capacity; reduce workload or explicitly increase budgets')
        with scope(self.profile, 'source_state'):
            state = f.sources(diffusion_time, backend='eager')
        torch._assert_async(torch.isfinite(state.embedding).all() & torch.isfinite(state.normalizer).all() &
                            (state.normalizer > 0).all(), 'Invalid live kernel state')
        work = full_spectrum_work(g, len(state.embedding))
        with scope(self.profile, 'kernel_tile_emission'):
            response = _torch_splat_responses(f, state, g, work, max(self.pixel_batch, 4096))
        # Candidate selection is discrete, like native KNN/topk. Recompute only
        # selected records through validated shared splat autograd to bound the graph.
        with torch.no_grad():
            filtered = m.kernel_filter_func(response, epsilon=m.thresholds[None, :], sharpness=m.sharpnesses[None, :])
            picked = filtered.topk(min(inner, n), dim=1).indices
        k = picked.shape[1]
        pixels = torch.arange(p, device=g.queries.device)[:, None].expand(-1, k).reshape(-1)
        with scope(self.profile, 'spectral_shading'):
            h, metric = _pixel_coefficients(f, state, g, pixels, picked.reshape(-1))
            selected_response = _responses_from_coefficients(h, metric, g.bary[pixels], e).reshape(p, k)
            # A rejected tile is a discrete selection, including zero-weight
            # filler slots: no output or gradient may leak back through it.
            admitted = work.membership[picked, g.tiles[:, None]]
            selected_response = torch.where(admitted, selected_response, 0.)
            proxy = SimpleNamespace(diffuse_heat=lambda *args, **kwargs: (selected_response, None))
            stub = selected_response[:, :, None]
            info = dict(albo_evals=stub, albo_evecs=stub, indices=picked,
                        distances=None, weights=None)
            value, _, top, weights = m.diffuse_heat_kernels(proxy, info)
            colors = m(value)
        channels = colors.shape[-1]
        rgb = m._mean_colour.sum()*0+g.queries.new_zeros((g.shape[0]*g.shape[1], channels))
        rgb = rgb.index_copy(0, g.pixels, colors).reshape(*g.shape, channels)
        if not trace:
            return rgb
        return rgb, dict(bins=work, outer=torch.arange(n, device=g.queries.device).expand(p, -1),
            response=response, top=top[:, :, 0].T, weights=weights[:, :, 0].T,
            selected_response=selected_response, filtered_response=filtered, query_embedding=g.queries,
            source_embedding=state.embedding.detach(),
            spectral_pairs=(work.membership*g.tile_lengths[None, :]).sum(),
            selection_backend='kernel_splat', tile_candidates_used_for_selection=True,
            faiss_index_rebuilt=False, kernel_triangle_support_constructed=False,
            dispatch='kernel_tile_queue', footprint_cutoff=0.,
            queue_count=work.count, queue_capacity=work.queue.numel(),
            contribution_capacity=n*p, backward_records=p*k,
            semantics='all-positive spectral heat then top-k; no native outer-50 preselection')

    def _hybrid(self, diffusion_time, trace, *, contributions=False):
        from hktex_splatting.rendering.resident import ResidentTopology
        f, g = self.field, self.surface
        m, e = f.model, f.eigen
        if self.max_bin_bytes <= 0:
            raise MemoryError('Hybrid buffer budget must be positive')
        inner = m.cfg.knn_inner_k or 30
        if not 1 <= inner <= 32:
            raise ValueError('Hybrid reconstruction uses the resident 1..32 reduction contract')
        backend = self.splat_backend
        with scope(self.profile, 'source_state'):
            state = f.sources(diffusion_time)
        torch._assert_async(torch.isfinite(state.embedding).all() & torch.isfinite(state.normalizer).all() &
                            (state.normalizer > 0).all(), 'Invalid live hybrid kernel state')
        with scope(self.profile, 'triangle_support'):
            pixel_candidates = None
            if self.hybrid_support.domain == 'footprint' and getattr(f,'validation_candidates',None) is None:
                # True kernel-driven splatting: each kernel decides its own
                # triangle footprint; no per-pixel candidate list is built.
                hs = self.hybrid_support
                support, stats = hs.select_footprint(
                    state.embedding, dispatch_geometry=self.hybrid_geometry,
                    max_records=self.max_contributions, max_dispatch_bytes=self.max_bin_bytes,
                    pool_cap=self.support_cap, profile=self.profile, reference=backend == 'torch',
                    keys_fn=(None if not getattr(f, 'footprint_weight_floor', 0.) else
                             lambda visible: f.footprint_support_keys(state, hs, visible,
                                 hs.footprint_radius, f.footprint_weight_floor)),
                    weight_floor=getattr(f, 'footprint_weight_floor', 0.))
            elif self.hybrid_support.domain == 'spectral' and getattr(f,'validation_candidates',None) is None:
                support, pixel_candidates, stats = self.hybrid_support.select_spectral(
                    f.selection_embedding, g, m.cfg.knn_outer_k,
                    dispatch_geometry=self.hybrid_geometry, max_records=self.max_contributions,
                    max_dispatch_bytes=self.max_bin_bytes, pool_cap=self.support_cap, profile=self.profile,
                    reference=backend == 'torch')
            else:
                support, stats = self.hybrid_support.select(m.kernel_face_ids, self.support_cap,
                    dispatch_geometry=self.hybrid_geometry, max_records=self.max_contributions,
                    max_dispatch_bytes=self.max_bin_bytes,profile=self.profile,
                    validation_candidates=getattr(f,'validation_candidates',None))
        self.last_support_stats=stats
        if (support.fragments*24+support.tasks*112+len(support.kernels)*128+
                len(g.pixels)*32*16 > self.max_bin_bytes):
            raise MemoryError('Hybrid coefficients/queue/pixel scratch exceed configured budget')
        if (stats['backend'] == 'kernel_footprint' and getattr(f, 'footprint_rank_prune', False)
                and len(support.kernels)):
            # Cheap no-grad coefficients bound each pair's weight over its
            # triangle. Pairs that can never reach a pixel's top-`inner` are
            # dropped before the differentiable pass, emit, merge and backward.
            with scope(self.profile, 'rank_prune'), torch.no_grad():
                bound_heat, bound_metric = f.coefficients(support, state,
                    topology=ResidentTopology(support, f.mesh, e._iso_embeddings))
                support, prune_stats = self.hybrid_support.rank_prune(
                    support, bound_heat, bound_metric, m.thresholds, m.sharpnesses, inner=inner,
                    sigma=e.heat_weighting.config.gaussian_std, distance_eps=e.heat_weighting.config.eps,
                    weighting=e.use_weighting, profile=self.profile)
                del bound_heat, bound_metric
            stats = dict(stats, **prune_stats)
            self.last_support_stats = stats
        with scope(self.profile, 'triangle_coefficients'):
            topology = ResidentTopology(support, f.mesh, e._iso_embeddings)
            heat, metric = f.coefficients(support, state, topology=topology)
        projection_stats = dict(cutoff=0., extra_dynamic_d2h_bytes=0)
        direct_spectral = (backend == 'triton' and pixel_candidates is not None
                           and pixel_candidates.shape[1] <= 128)
        direct_footprint = backend == 'triton' and stats['backend'] == 'kernel_footprint'
        setup_stage = ('footprint_tile_setup' if direct_footprint else
                       'spectral_pixel_tile_setup' if direct_spectral else 'kernel_triangle_tile_queue')
        with scope(self.profile, setup_stage):
            work = triangle_tile_work(
                support, self.hybrid_geometry, g, backend, self.hybrid_patch_tiles,
                direct_spectral=direct_spectral, direct_footprint=direct_footprint)
            work.profile = self.profile
            work.capture_response = trace
            work.pixel_candidates = pixel_candidates
        if not len(g.pixels):
            # Match the shared backward operator's zero adjoints for appearance/filter inputs even
            # on an empty view, so Adam still decays their existing moments.
            zero = (m._mean_colour.sum()+m.kernel_colours.sum()+m.thresholds.sum()+m.sharpnesses.sum())*0
            rgb = zero+heat.new_zeros((0, m._mean_colour.shape[1]))
            work.selected_entries = torch.empty((0, 32), device=heat.device, dtype=torch.long)
            work.selected_weights = heat.new_zeros((0, 32))
            work.record_entries = torch.empty(0, device=heat.device, dtype=torch.long)
            work.responses = heat.new_empty(0)
        elif backend == 'triton':
            with scope(self.profile, 'splat_forward'):
                rgb = _hybrid_device(heat, metric, m.kernel_colours, m._mean_colour, m.thresholds, m.sharpnesses,
                                      work, inner, e.heat_weighting.config.gaussian_std, e.heat_weighting.config.eps)
        else:
            with scope(self.profile, 'hybrid_eager_reduction'):
                rgb = _hybrid_eager(f, heat, metric, work, inner)
        colors = m(rgb)
        channels = colors.shape[-1]
        image = m._mean_colour.sum()*0+g.embedding.new_zeros((g.shape[0]*g.shape[1], channels))
        image = image.index_copy(0, g.pixels, colors).reshape(*g.shape, channels)
        if contributions:
            with scope(self.profile, 'training_contributions'):
                top = torch.full_like(work.selected_entries, -1)
                if len(support.kernels):
                    top = torch.where((work.selected_entries >= 0) & (work.selected_entries < len(support.kernels)),
                        support.kernels[work.selected_entries.clamp(0, len(support.kernels)-1).long()].long(), -1)
                tape = dict(top=top, weights=work.selected_weights, support_kernels=support.kernels)
                return image, tape
        if not trace:
            return image
        width = max(1, support.maximum)
        lane = torch.arange(width, device=heat.device)[None, :]
        valid = lane < support.counts[g.face_ids, None]
        records = work.pixel_offsets[:-1, None]+lane
        entry = torch.full_like(records, -1)
        response = heat.new_zeros(records.shape)
        filtered_response = heat.new_zeros(records.shape)
        if support.fragments:
            entry[valid] = work.record_entries[records[valid]].long()
            response[valid] = work.responses[records[valid]]
            filtered_response[valid] = work.record_weights[records[valid]]
        outer = torch.full_like(entry, -1)
        top = torch.full_like(work.selected_entries, -1)
        if len(support.kernels):
            outer = torch.where(entry >= 0, support.kernels[entry.clamp_min(0)].long(), -1)
            top = torch.where((work.selected_entries >= 0) & (work.selected_entries < len(support.kernels)),
                support.kernels[work.selected_entries.clamp(0, len(support.kernels)-1).long()].long(), -1)
        return image, dict(bins=work, outer=outer, response=response, filtered_response=filtered_response, top=top, weights=work.selected_weights,
            corner_heat=heat, gram=metric, mapping_kernels=support.kernels, entry_faces=support.entry_faces,
            selected_entries=work.selected_entries, support=stats, projection=projection_stats,
            query_embedding=g.queries, source_embedding=state.embedding.detach(),
            spectral_pairs=len(support.kernels)*3, coefficient_pairs=len(support.kernels),
            spectral_corner_evaluations=len(support.kernels)*3, spectral_modes=state.phi.shape[1],
            pixel_contributions=support.fragments, emitted_pixel_contributions=int((work.record_entries >= 0).sum()),
            selection_backend=stats['backend'],
            tile_candidates_used_for_selection=True, faiss_index_rebuilt=False,
            kernel_triangle_support_constructed=True,
            dispatch=('footprint_tile_csr' if work.direct_footprint else
                      'spectral_pixel_tile' if work.direct_spectral else 'kernel_footprint_tile_queue'
                      if stats.get('backend') == 'kernel_footprint' else 'kernel_triangle_tile_queue'),
            footprint_cutoff=float(stats.get('footprint_radius') or 0.), queue_count=work.count,
            queue_capacity=len(work.keys), contribution_capacity=support.fragments,
            backward_records=len(g.pixels)*32,
            semantics=('Spectral pixel KNN membership; triangle-union coefficients' if pixel_candidates is not None else
                'Kernel-driven footprint splatting (attenuation < tau omitted)' if stats.get('backend') == 'kernel_footprint' else
                'Approximate kernel-seeded graph support')+'; ascending source-ID ties; fresh corner coefficients')
