"""Build ordered kernel–triangle support for HKS.

KernelSurfaceSupport provides the two HKS policies. Spectral support finds
each visible pixel's nearest sources and combines their IDs by triangle.
Footprint support gives each kernel every visible triangle within its cutoff
radius. Both return a face-major sparse mapping for corner evaluation and splatting.
"""
from contextlib import nullcontext
from dataclasses import dataclass
import torch


class KernelSurfaceSupport:
    """Per-forward kernel/triangle support in the spectral embedding.

    domain='spectral': invert each visible pixel's native KNN into triangle CSR
    (rasterized HKTex, pixel-driven). domain='footprint': each kernel reaches every
    visible triangle within its cutoff radius (kernel-driven splatting). select()
    replays fixed native candidate lists for the validation gate in either domain.
    Only the mesh and embedding are fixed; pairs and coefficients are fresh each forward.
    """
    def __init__(self, faces, embedding, *, domain, footprint_radius=None, footprint_tau=None):
        if len(faces) < 1: raise ValueError('Expected a nonempty mesh')
        if domain not in ('spectral', 'footprint'): raise ValueError('Unknown support domain')
        self.domain = domain
        self.faces, self.embedding = faces, embedding
        self._versions = (faces._version, embedding._version)
        self.footprint_radius, self.footprint_tau = footprint_radius, footprint_tau
        if domain == 'footprint':
            if footprint_radius is None or not footprint_radius >= 0:
                raise ValueError('Footprint support requires a nonnegative spectral radius')
            # Fixed per-triangle embedding balls. A pixel embedding is a
            # barycentric blend of its three vertex embeddings, so it lies
            # inside B(centroid, radius) of its triangle.
            corners = embedding.detach()[faces.long()].double()  # [F, 3, D]
            self.face_centroids = corners.mean(1)
            self.face_radii = (corners-self.face_centroids[:, None]).norm(dim=-1).amax(1)
            self.center_sq = self.face_centroids.square().sum(1)
            reach = self.face_radii + footprint_radius
            self.reach_sq = (reach + 1e-9*(1+reach)).square()

    def valid(self):
        """True while the fixed faces and embedding tensors are unmodified."""
        return self._versions == (self.faces._version, self.embedding._version)

    @torch.no_grad()
    def select_spectral(self, sources, surface, neighbors, *, dispatch_geometry,
                        max_records, max_dispatch_bytes, pool_cap=0, profile=False, reference=False):
        """Invert native pixel KNN into triangle CSR without a mesh-hop cutoff.

        Each forward searches CURRENT source embeddings with bounded float64
        matrix distances. The independent oracle uses direct cdist instead.
        Coefficients are shared by the union of pixel candidates on each triangle;
        the emitter retains each pixel's own KNN membership. Selection is discrete
        just as in native HKTex; floating coefficients remain differentiable.
        """
        if self.domain != 'spectral' or not self.valid() or not dispatch_geometry.valid():
            raise ValueError('Invalid spectral support geometry')
        source_count = len(sources)
        face_count = len(self.faces)
        pixel_count = len(surface.pixels)
        if source_count < 1 or source_count >= 2**31 or source_count * face_count >= 2**63 or neighbors < 1:
            raise ValueError('Invalid spectral source count or neighbor rank')
        if sources.device != self.embedding.device or sources.shape[1:] != self.embedding.shape[1:]:
            raise ValueError('Source embeddings differ from fixed geometry')
        rank = min(neighbors, source_count)
        candidate_count = pixel_count * rank
        if candidate_count > max_records or candidate_count * 24 > max_dispatch_bytes:
            raise MemoryError('Spectral pixel candidates exceed configured budget')
        with _scope(profile, 'spectral_pixel_candidates'):
            live_sources = sources.detach().double()
            source_norms = None if reference else live_sources.square().sum(dim=1)
            candidates = torch.empty((pixel_count, rank), device=sources.device, dtype=torch.long)
            chunk_size = min(4096, max_dispatch_bytes // (source_count * 8 * 4))
            if chunk_size < 1:
                raise MemoryError('Spectral distance scratch exceeds configured budget')
            for begin in range(0, pixel_count, chunk_size):
                batch = slice(begin, begin + chunk_size)
                query = surface.queries[batch].double()
                if reference:
                    distance = torch.cdist(query, live_sources, compute_mode='donot_use_mm_for_euclid_dist')
                else:
                    # Reuse the dense bias as the GEMM output. This keeps FP64
                    # distance arithmetic and the top-k policy while avoiding
                    # a second matrix and the bias copy into it.
                    distance = query.square().sum(1, keepdim=True) + source_norms[None, :]
                    distance.addmm_(query, live_sources.T, beta=1, alpha=-2).clamp_min_(0)
                nearest = distance.topk(rank, dim=1, largest=False, sorted=False).indices
                candidates[batch] = nearest.sort(dim=1).values
        with _scope(profile, 'spectral_triangle_union'):
            keys = (surface.face_ids[:, None] * source_count + candidates).flatten().unique(sorted=True)
            mapping, maximum = self._support_from_keys(keys, source_count, dispatch_geometry,
                pool_cap, max_records, max_dispatch_bytes, 'Spectral triangle union')
        return mapping, candidates, dict(backend='spectral_pixel_union', approximate=False,
            source_count=source_count, neighbor_rank=rank, retained_pairs=len(keys),
            maximum_face_support=maximum, dynamic_topology_policy='fresh_spectral_knn_each_forward',
            support_engine='spectral_knn_triangle_union',
            influence_bound='Per-pixel float64 spectral KNN membership; no graph-hop truncation')

    def _support_from_keys(self, keys, source_count, dispatch_geometry, pool_cap,
                           max_records, max_dispatch_bytes, label):
        """Sorted unique face*N+kernel keys -> face-major DeviceSupport CSR."""
        face_count = len(self.faces)
        entry_faces, kernels = keys // source_count, keys % source_count
        # Face IDs were checked by geometry preparation. A known output
        # size avoids bincount's dynamic maximum discovery on CUDA.
        counts = entry_faces.new_zeros(face_count)
        counts.scatter_add_(0, entry_faces, torch.ones_like(entry_faces))
        offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        maximum, tasks, fragments = torch.stack((counts.amax(),
            (counts*dispatch_geometry.face_counts).sum(),
            (counts*dispatch_geometry.pixel_counts_device).sum())).cpu().tolist()
        if pool_cap and maximum > pool_cap:
            raise RuntimeError(label+' exceeds --support-cap; no pairs dropped')
        check_sizes(len(keys), maximum, tasks, fragments, max_records, max_dispatch_bytes)
        mapping = DeviceSupport(counts, offsets, kernels.int(), entry_faces.int(), source_count,
                                maximum, tasks, fragments, self, dispatch_geometry)
        return mapping, maximum

    # 'fused' (default; CUDA + Triton): float64 GEMM, then one Triton pass for
    # base + (-2)dot <= reach_sq. 'torch': the same predicate with Torch ops.
    footprint_engine = 'fused'

    @torch.no_grad()
    def select_footprint(self, sources, *, dispatch_geometry, max_records, max_dispatch_bytes,
                         pool_cap=0, profile=False, reference=False, keys_fn=None, weight_floor=0.):
        """Kernel-driven support: each kernel reaches every visible triangle in its footprint.

        Distance footprint: kernel s covers triangle T iff ||e_s - c_T|| - r_T <= r_c,
        where B(c_T, r_T) bounds every pixel embedding on T, so omitted pairs have
        Gaussian attenuation below tau. With keys_fn (weight floor > 0) the caller
        supplies the tighter exact per-face filtered-weight footprint instead.
        No pixel search and no per-pixel candidate list: membership is per kernel.
        """
        if self.domain != 'footprint' or not self.valid() or not dispatch_geometry.valid():
            raise ValueError('Invalid footprint support geometry')
        source_count = len(sources)
        if source_count < 1 or source_count >= 2**31 or source_count * len(self.faces) >= 2**63:
            raise ValueError('Invalid footprint source count')
        if sources.device != self.embedding.device or sources.shape[1:] != self.embedding.shape[1:]:
            raise ValueError('Source embeddings differ from fixed geometry')
        visible = torch.nonzero(dispatch_geometry.pixel_counts_device > 0).flatten()
        if keys_fn is not None:
            with _scope(profile, 'footprint_weight_bound'):
                keys = keys_fn(visible)
        elif not reference and source_count * 32 <= max_dispatch_bytes:
            # Rows are visible faces in ascending order, so nonzero emits the
            # face-major CSR order directly, even across consecutive chunks.
            # The (face, kernel) predicate is bit-identical to the original
            # center_sq + norms - 2 c.e (float64 addmm) <= reach_sq test; the
            # former clamp_min_(0) is dropped because reach_sq > 0, so a negative
            # rounded distance passes either way. CSR is built from the pairs and
            # per-row counts directly: no face*N+kernel keys, no div/mod, no scatter.
            with _scope(profile, 'footprint_kernel_triangles'):
                live = sources.detach().double()
                norms = live.square().sum(1)
                fused = self.footprint_engine == 'fused' and live.is_cuda and _triton_threshold() is not None
                # Scratch per entry is a float64 matrix + 1-byte mask (9 B). Fused
                # chunks use <= 9/16 of the byte budget (torch/original: 9/32), so
                # the observed 13.3k kernels x 6.7k visible faces fit one 2 GiB chunk.
                rows = max_dispatch_bytes // (source_count * (16 if fused else 32))
                counts = torch.zeros(len(self.faces), device=live.device, dtype=torch.long)
                kernels, entry_faces = [], []
                for ids in visible.split(rows):
                    if fused:
                        # Plain float64 GEMM (the addmm accumulation; tested bit-identical),
                        # then base add, exact -2 scaling and compare in one pass.
                        dot = self.face_centroids[ids] @ live.T
                        hit = _triton_threshold()(dot, self.center_sq[ids], self.reach_sq[ids], norms)
                        del dot
                    else:
                        dist = self.center_sq[ids, None] + norms[None, :]
                        dist.addmm_(self.face_centroids[ids], live.T, alpha=-2)
                        hit = dist <= self.reach_sq[ids, None]
                        del dist
                    face, kernel = torch.nonzero(hit, as_tuple=True)
                    # face is ascending: per-row counts from its run boundaries.
                    bounds = torch.searchsorted(face, torch.arange(len(ids)+1, device=face.device))
                    counts[ids] = bounds.diff()
                    kernels.append(kernel.int())
                    entry_faces.append(ids.int()[face])
                if not kernels:  # no visible face
                    kernels, entry_faces = [visible.new_empty(0, dtype=torch.int32)], [visible.new_empty(0, dtype=torch.int32)]
                kernels = kernels[0] if len(kernels) == 1 else torch.cat(kernels)
                entry_faces = entry_faces[0] if len(entry_faces) == 1 else torch.cat(entry_faces)
            with _scope(profile, 'footprint_triangle_csr'):
                mapping, maximum = self._support_from_pairs(counts, kernels, entry_faces, source_count,
                    dispatch_geometry, pool_cap, max_records, max_dispatch_bytes, 'Footprint triangle support')
            return mapping, self._footprint_stats(source_count, len(kernels), visible, maximum, weight_floor, False)
        else:
            # Independent cdist oracle and fallback when a full row cannot fit.
            with _scope(profile, 'footprint_kernel_triangles'):
                centers = self.face_centroids[visible]
                # Conservative reach per visible triangle, with float64 slack.
                reach = self.face_radii[visible] + self.footprint_radius
                reach = reach + 1e-9*(1+reach)
                reach_sq = reach.square()
                live_sources = sources.detach().double()
                center_norms = centers.square().sum(1)
                chunk_size = min(4096, max_dispatch_bytes // (max(1, len(visible)) * 8 * 4))
                if chunk_size < 1:
                    raise MemoryError('Footprint distance scratch exceeds configured budget')
                keys = []
                for begin in range(0, source_count, chunk_size):
                    block = live_sources[begin:begin+chunk_size]
                    if reference:
                        covered = torch.cdist(block, centers, compute_mode='donot_use_mm_for_euclid_dist') <= reach[None, :]
                    else:
                        distance = block.square().sum(1, keepdim=True) + center_norms[None, :]
                        distance.addmm_(block, centers.T, beta=1, alpha=-2).clamp_min_(0)
                        covered = distance <= reach_sq[None, :]
                    kernel, face = torch.nonzero(covered, as_tuple=True)
                    keys.append(visible[face]*source_count + kernel + begin)
                keys = torch.cat(keys).sort().values if keys else visible.new_empty(0)
        with _scope(profile, 'footprint_triangle_csr'):
            mapping, maximum = self._support_from_keys(keys, source_count, dispatch_geometry,
                pool_cap, max_records, max_dispatch_bytes, 'Footprint triangle support')
        return mapping, self._footprint_stats(source_count, len(keys), visible, maximum, weight_floor, keys_fn is not None)

    def _support_from_pairs(self, counts, kernels, entry_faces, source_count, dispatch_geometry,
                            pool_cap, max_records, max_dispatch_bytes, label):
        """Face-major (kernel, face) int32 pairs + per-face counts -> DeviceSupport CSR.

        Same tensors and checks as _support_from_keys for the same sorted pairs.
        """
        offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        maximum, tasks, fragments = torch.stack((counts.amax(),
            (counts*dispatch_geometry.face_counts).sum(),
            (counts*dispatch_geometry.pixel_counts_device).sum())).cpu().tolist()
        if pool_cap and maximum > pool_cap:
            raise RuntimeError(label+' exceeds --support-cap; no pairs dropped')
        check_sizes(len(kernels), maximum, tasks, fragments, max_records, max_dispatch_bytes)
        mapping = DeviceSupport(counts, offsets, kernels, entry_faces, source_count,
                                maximum, tasks, fragments, self, dispatch_geometry)
        return mapping, maximum

    def _footprint_stats(self, source_count, pairs, visible, maximum, weight_floor, pruned):
        return dict(backend='kernel_footprint', approximate=True,
            source_count=source_count, retained_pairs=pairs, visible_faces=len(visible),
            weight_floor=weight_floor if pruned else 0.,
            maximum_face_support=maximum, footprint_radius=self.footprint_radius,
            footprint_tau=self.footprint_tau, dynamic_topology_policy='fresh_kernel_footprint_each_forward',
            support_engine='dense_gemm_weight_bound' if pruned else 'kernel_footprint_triangle_balls',
            influence_bound='Gaussian attenuation < tau outside each footprint'+
                ('; exact per-face filtered-weight bound < floor omitted' if pruned else '')+
                '; no KNN rank cutoff')

    @torch.no_grad()
    def rank_prune(self, support, heat, metric, epsilon, sharpness, *, inner, sigma,
                   distance_eps, weighting=True, profile=False):
        """Drop footprint pairs that cannot enter any pixel's top-`inner` on their triangle.

        Lossless for the top-k reconstruction. On triangle T, pixel heat is a
        barycentric blend of the corner heats, so it lies in [min h_i, max h_i].
        The squared spectral distance b^T G b is convex on the simplex. Its maximum
        is the largest corner value. Its minimum is at least
        (||e_s - c_T|| - r_T)^2, from the triangle's embedding ball. The filter is
        monotone in the response. That gives bounds L <= w(p) <= U for every
        pixel p on T. If at least `inner` pairs on T have L >= t > U_s, then pair s
        is strictly outside every pixel's top-`inner`. Dropping it changes no
        selected entry, weight, RGB or gradient. Bounds are widened beyond float32
        rounding. Faces with at most `inner` pairs keep all their pairs.
        """
        if self.domain != 'footprint' or not support.valid():
            raise ValueError('Rank pruning needs current footprint support')
        n = len(support.kernels)
        if n == 0:
            return support, dict(rank_pruned_pairs=0)
        with _scope(profile, 'footprint_rank_bounds'):
            k = support.kernels.long()
            faces = support.entry_faces.long()
            h = heat.detach().double()
            g = metric.detach().double()
            hmag = h.abs().amax(1)
            hlo = h.amin(1) - 1e-5*hmag
            hhi = h.amax(1) + 1e-5*hmag
            if weighting:
                gmag = g[:, :3].abs().amax(1)
                dmax = g[:, :3].amax(1) + 1e-5*gmag + 1e-12
                # ||c_T - e_s||^2 = (1/9) * 1^T G 1 with G symmetric (off-diagonals stored once).
                centre = ((g[:, :3].sum(1) + 2*g[:, 3:].sum(1))/9).clamp_min(0).sqrt()
                near = (centre - self.face_radii[faces]*(1+1e-6) - 1e-9).clamp_min(0)
                dmin = (near.square() - 1e-5*gmag - 1e-12).clamp_min(0)
                scale = 2*sigma*sigma
                alo = torch.exp(-(dmax+distance_eps)/scale)
                ahi = torch.exp(-(dmin+distance_eps)/scale)
                ends = torch.stack((hlo*alo, hlo*ahi, hhi*alo, hhi*ahi), 1)
                rlo, rhi = ends.amin(1), ends.amax(1)
            else:
                rlo, rhi = hlo, hhi
            rmag = torch.maximum(rlo.abs(), rhi.abs())
            rlo, rhi = rlo - 1e-6*rmag - 1e-30, rhi + 1e-6*rmag + 1e-30
            ep = epsilon.detach().reshape(-1)[k].double()
            sh = sharpness.detach().reshape(-1)[k].double()
            y0 = torch.sigmoid(-sh*ep)
            den = torch.sigmoid(sh*(1-ep)) - y0 + 1e-8
            def weight(r):
                return ((torch.sigmoid(sh*(r-ep)) - y0)/den).clamp(0, 1)
            wa, wb = weight(rlo), weight(rhi)
            margin = 1e-6 + 1e-6/den.abs().clamp_min(1e-6)
            lower = torch.minimum(wa, wb) - margin
            upper = torch.maximum(wa, wb) + margin
        with _scope(profile, 'footprint_rank_threshold'):
            # inner-th largest lower bound per face: sort by lower bound
            # (descending), then stable by face, so ranks restart per CSR segment.
            order = torch.argsort(lower, descending=True)
            order = order[torch.argsort(faces[order], stable=True)]
            sorted_faces = faces[order]
            rank = torch.arange(n, device=faces.device) - support.offsets[sorted_faces]
            at = rank == inner-1
            threshold = torch.full((len(self.faces),), -float('inf'), device=faces.device, dtype=lower.dtype)
            threshold[sorted_faces[at]] = lower[order[at]]
            keep = upper >= threshold[faces]
        with _scope(profile, 'footprint_rank_csr'):
            kernels, entry_faces = support.kernels[keep], support.entry_faces[keep]
            counts = support.counts.new_zeros(len(self.faces))
            counts.scatter_add_(0, entry_faces.long(), torch.ones_like(entry_faces, dtype=counts.dtype))
            offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
            dg = support.dispatch_geometry
            maximum, tasks, fragments, kept = torch.stack((counts.amax(), (counts*dg.face_counts).sum(),
                (counts*dg.pixel_counts_device).sum(), counts.sum())).cpu().tolist()
        pruned = DeviceSupport(counts, offsets, kernels, entry_faces, support.source_count,
                               maximum, tasks, fragments, self, dg)
        return pruned, dict(rank_prune_inner=inner, rank_candidate_pairs=n, retained_pairs=kept,
                            rank_pruned_pairs=n-kept, maximum_face_support=maximum,
                            rank_prune='lossless top-%d bound per triangle' % inner)

    @torch.no_grad()
    def select(self, source_faces, pool_cap=0, *, dispatch_geometry, max_records=1048576,
               max_dispatch_bytes=512*1024**2, profile=False, validation_candidates):
        """Validation-only replay of fixed native candidate lists (one list per distinct face).

        Used by native_candidate_replay in both domains; each validation face's
        native KNN list is exact for its single query, with no union across pixels.
        """
        if not self.valid() or not dispatch_geometry.valid(): raise ValueError('Fixed support geometry changed')
        f, n, device = len(self.faces), len(source_faces), self.faces.device
        if (source_faces.device != device or source_faces.ndim != 1 or n < 1 or n >= 2**31 or n*f >= 2**63 or
                dispatch_geometry.pixel_counts_device.numel() != f or dispatch_geometry.face_counts.numel() != f):
            raise ValueError('Invalid source table or dispatch geometry')
        faces, ids = validation_candidates
        if (faces.ndim != 1 or ids.ndim != 2 or len(faces) != len(ids) or
                faces.device != device or ids.device != device or
                faces.dtype not in (torch.int32, torch.int64) or ids.dtype not in (torch.int32, torch.int64) or
                len(faces.unique()) != len(faces)):
            raise ValueError('Replay requires one native candidate list per distinct face')
        if ids.numel() > min(max_records, max_dispatch_bytes//64):
            raise MemoryError('Replay candidates exceed budget; no pairs silently dropped')
        torch._assert_async(((ids >= 0) & (ids < n)).all() & ((faces >= 0) & (faces < f)).all(),
            'Invalid native replay candidates')
        with _scope(profile, 'support_visibility_intersection'):
            keys = (faces.long()[:, None]*n + ids.long()).flatten().unique(sorted=True)
            keys = keys[dispatch_geometry.pixel_counts_device[keys // n] > 0]
            mapping, maximum = self._support_from_keys(keys, n, dispatch_geometry,
                pool_cap, max_records, max_dispatch_bytes, 'Native replay support')
        return mapping, dict(backend='native_candidates_validation_only', approximate=True,
            source_count=n, retained_pairs=len(keys), maximum_face_support=maximum,
            dynamic_topology_policy='fixed_native_candidates_validation_only',
            support_engine='native_candidate_replay',
            influence_bound='Exact native KNN list per validation face')


_THRESHOLD = []


def _triton_threshold():
    """Lazily import the fused Triton threshold; None when Triton is unavailable."""
    if not _THRESHOLD:
        try:
            from hktex_splatting.knn_heat.footprint_triton import footprint_threshold
        except ImportError:
            footprint_threshold = None
        _THRESHOLD.append(footprint_threshold)
    return _THRESHOLD[0]


def _scope(enabled, name):
    if hasattr(enabled, 'stage'): return enabled.stage('selector::'+name)
    return torch.profiler.record_function('support::resident_'+name) if enabled else nullcontext()


def check_sizes(pairs, maximum, tasks, fragments, max_records, max_dispatch_bytes):
    """Host integers only; check before compact allocations or narrowing IDs."""
    if min(pairs, maximum, tasks, fragments) < 0:
        raise ValueError('Negative resident allocation size')
    if max(pairs, tasks, fragments) >= 2**31:
        raise ValueError('Resident support/work requires int32-indexable sizes')
    if max_records < 1 or fragments > max_records:
        raise ValueError('Resident path requires one bounded record batch; increase --max-records')
    # Logical compact support/task/bin footprint; sort workspace is additional.
    if pairs*52+tasks*40 > max_dispatch_bytes:
        raise MemoryError('Resident support/dispatch exceeds configured byte bound')


@dataclass(frozen=True)
class DeviceSupport:
    """Own the current forward's ordered kernel/triangle CSR and allocation metadata."""
    counts: torch.Tensor
    offsets: torch.Tensor
    kernels: torch.Tensor
    entry_faces: torch.Tensor
    source_count: int
    maximum: int
    tasks: int
    fragments: int
    geometry: object
    dispatch_geometry: object

    def __post_init__(self):
        tensors = (self.counts, self.offsets, self.kernels, self.entry_faces)
        object.__setattr__(self, '_versions', tuple(t._version for t in tensors))

    def valid(self):
        """True while this CSR and its geometry/dispatch inputs are unmodified."""
        return (tuple(t._version for t in (self.counts, self.offsets, self.kernels, self.entry_faces)) == self._versions
                and self.geometry.valid() and self.dispatch_geometry.valid())
