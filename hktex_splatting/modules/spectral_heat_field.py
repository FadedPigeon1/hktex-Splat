"""Prepare the live heat-kernel field for each HKS forward.

LiveHeatField reads the current kernel parameters from the HKTex model and
uses the fixed spectral archive to prepare source state and triangle-corner
coefficients. Its eager path is the independent correctness reference.
"""
from dataclasses import dataclass
from contextlib import nullcontext
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint


def footprint_radius(tau, sigma, eps):
    """Spectral radius beyond which exp(-(d^2+eps)/(2 sigma^2)) < tau."""
    if not 0 < tau < 1 or not sigma > 0:
        raise ValueError('Footprint tau must lie in (0, 1) and sigma must be positive')
    return float(np.sqrt(max(0., 2*sigma*sigma*np.log(1/tau)-eps)))


@dataclass
class SourceState:
    """Differentiable source grid, decay, normalization and embedding values for one forward."""
    grid_ids: torch.Tensor
    grid_weights: torch.Tensor
    decay: torch.Tensor
    phi: torch.Tensor
    normalizer: torch.Tensor
    embedding: torch.Tensor


class LiveHeatField:
    """Refresh source state and triangle-corner coefficients from the original HKTex model."""
    def __init__(self, trainer, pair_chunk=1024, checkpoint_chunks=True,
                 coefficient_backend='eager', profile=False):
        self.model, self.mesh, self.eigen = trainer.model, trainer.mesh, trainer.eigalbo_interp
        m, e = self.model, self.eigen
        if (m.cfg.out_net or m.cfg.normalize_colours or m.cfg.power_diffused_diracs != 1 or not e.use_weighting or
            e.heat_weighting.config.kernel != 'gaussian' or e.heat_weighting.config.normalize):
            raise ValueError('Requires the audited RGB, unnormalized spectral-distance weighting recipe')
        if pair_chunk < 1:
            raise ValueError('pair_chunk must be positive')
        self.pair_chunk, self.checkpoint_chunks = pair_chunk, checkpoint_chunks
        if coefficient_backend not in ('eager', 'triton'):
            raise ValueError('Unknown coefficient backend')
        self.coefficient_backend, self.profile = coefficient_backend, profile
        from hktex_splatting.knn_heat.triangle_kernel_support import KernelSurfaceSupport
        options=getattr(trainer,'surface_options',{})
        domain=options.get('support_domain','footprint')
        tau=radius=None
        self.footprint_weight_floor=float(options.get('footprint_weight_floor',0.))
        self.footprint_rank_prune=bool(options.get('footprint_rank_prune',False))
        if domain=='footprint':
            tau=float(options.get('footprint_tau',1e-2))
            radius=footprint_radius(tau,e.heat_weighting.config.gaussian_std,e.heat_weighting.config.eps)
        support=getattr(trainer,'_kernel_surface_support',None)
        if (support is None or support.domain!=domain or support.faces is not self.mesh.faces or
                support.embedding is not e._iso_embeddings or not support.valid() or
                getattr(support,'footprint_radius',None)!=radius):
            support=KernelSurfaceSupport(self.mesh.faces,e._iso_embeddings,domain=domain,
                footprint_radius=radius,footprint_tau=tau)
            trainer._kernel_surface_support=support
        self.kernel_surface_support=support


    def _source_geometry(self):
        """Consume prepared geometry once, rebuilding it if its inputs changed."""
        locations = self.model.kernel_locations
        face_ids = self.model.kernel_face_ids
        prepared = getattr(self, 'prepared_source_geometry', None)
        self.prepared_source_geometry = None
        if (prepared is not None and prepared[2] is locations
                and prepared[3] == locations._version and prepared[4] is face_ids
                and prepared[5] == face_ids._version and prepared[6] == torch.is_grad_enabled()):
            vertices, bary = prepared[:2]
            return vertices.long(), bary
        vertices = self.mesh.get_face_vertices(face_ids).long()
        return vertices, self.mesh.cartesian_to_barycentric(locations, vertices)

    def sources(self, diffusion_time=None, *, backend=None):
        """Refresh differentiable source state; eager remains the independent oracle."""
        m, e = self.model, self.eigen
        vertices, bary = self._source_geometry()
        # Native GeodesicOpt optionally reads detached barycentric metadata
        # from the location parameter. Keep the live barycentrics for autograd.
        if hasattr(m, 'save_barycentric_locations'):
            m.save_barycentric_locations(bary)
        needs_selection = (self.kernel_surface_support.domain == 'spectral'
                           and getattr(self, 'validation_candidates', None) is None)
        cfg = e.cfg
        backend = self.coefficient_backend if backend is None else backend
        # Preserve extended time overrides accepted by the original formula.
        # The fused source operator handles source-wise CUDA float32 times.
        if (backend == 'triton' and diffusion_time is not None and
                (not isinstance(diffusion_time, torch.Tensor) or
                 diffusion_time.dtype != m.kernel_locations.dtype or
                 diffusion_time.device != m.kernel_locations.device or
                 diffusion_time.numel() not in (1, len(vertices)) or
                 diffusion_time.ndim > 2 or
                 (diffusion_time.ndim == 2 and diffusion_time.shape[1] != 1))):
            backend = 'eager'
        if (backend == 'triton' and e.knn_gather.config.select_impl == 'bilinear4' and
                e.knn_gather.config.compile_select):
            from hktex_splatting.modules.spectral_heat_coefficients import fused_source_grid
            gi, gw = fused_source_grid(e._smp_coords_angle, e._smp_coords_scale,
                m.angles, m.anisotropies, scale_map=cfg.grid_scale_map,
                grid_layout=e.GRID_CONFIGURATION, eps=cfg.grid_eps, clamp_unit=cfg.grid_clamp_unit)
        else:
            gi, gw = e.knn_gather.select_grid(
                e._smp_coords_angle, e._smp_coords_scale, m.angles, m.anisotropies,
                abs_sin=cfg.grid_abs_sin, scale_map=cfg.grid_scale_map,
                grid_layout=e.GRID_CONFIGURATION, eps=cfg.grid_eps, clamp_unit=cfg.grid_clamp_unit)
        t = m.diff_times if diffusion_time is None else diffusion_time
        if backend == 'triton':
            from hktex_splatting.modules.spectral_heat_coefficients import fused_source_state
            if needs_selection:
                # Keep canonical Torch rounding at the discrete KNN cutoff.
                with torch.no_grad():
                    self.selection_embedding = self._interpolate_embedding(vertices, bary)
            t = t.reshape(-1).expand(len(vertices))
            decay, phi, normalizer, embedding = fused_source_state(vertices, bary, gi, gw, t, e,
                                                                    profile=self.profile)
            return SourceState(gi, gw, decay, phi, normalizer, embedding)
        if backend != 'eager':
            raise ValueError('Unknown source preparation backend')
        vals, phi = e.knn_gather.gather_src(gi, gw, vertices, bary,
                                            e._eigen_val_knn, e._eigen_vec_knn)
        if t.ndim == 1:
            t = t[:, None]
        decay = torch.exp(-vals*t)
        normalizer = (decay*phi*phi).sum(-1)+e.knn_heat.config.eps
        embedding = self._interpolate_embedding(vertices, bary)
        if needs_selection:
            self.selection_embedding = embedding.detach()
        return SourceState(gi, gw, decay, phi, normalizer, embedding)

    @torch.no_grad()
    def footprint_support_keys(self, state, support, visible, radius, floor, max_elements=1<<24):
        """Kernel-driven footprint: every (visible face, kernel) pair that can reach `floor`.

        Exact upper bound of a kernel's filtered weight anywhere on a face:
        heat is linear in barycentrics, so its face maximum is the largest corner
        heat; Gaussian attenuation is bounded with the face's embedding ball; the
        original soft-step filter is monotone in the response.

        All kernel x visible-vertex heats come from dense TF32 tensor-core GEMMs,
        one per spectral grid cell (heat = sum_s w_s A_k . E_cell_s[v], with
        A_k = decay*phi/normalizer). A provable TF32 error margin keeps the bound
        conservative. Returns sorted face*N+kernel keys; no unique/sort needed.
        Only survivors reach the exact float32 coefficient kernels.
        """
        m, e = self.model, self.eigen
        n = state.phi.shape[0]
        evec = e._eigen_vec_knn                                         # [M, V, E]
        faces = self.mesh.faces[visible].long()                         # [Fv, 3]
        verts, local = torch.unique(faces, return_inverse=True)         # small: visible only
        A = (state.decay*state.phi/state.normalizer[:, None]).detach().float()
        gi = state.grid_ids.reshape(-1).long()
        gw = state.grid_weights.detach().reshape(-1).float()
        rows = torch.arange(n, device=A.device).repeat_interleave(4)
        order = torch.argsort(gi)
        counts = torch.bincount(gi, minlength=evec.shape[0]).cpu().tolist()
        heat = A.new_zeros((n, len(verts)))
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            start = 0
            for cell, count in enumerate(counts):
                if not count:
                    continue
                idx = order[start:start+count]
                start += count
                k = rows[idx]
                heat.index_add_(0, k, (A[k]*gw[idx, None]) @ evec[cell, verts].T)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32
        # TF32 dot error <= ~2^-10 |A_k| |E_c[v]|; grid weights are convex, so
        # 2^-8 |A_k| max_c |E_c[v]| is a safe upper margin on each vertex heat.
        cached = getattr(support, '_evec_maxnorm', None)
        if cached is None or cached[0] is not evec:
            cached = (evec, evec.norm(dim=-1).amax(0).float())
            support._evec_maxnorm = cached
        vertex_norm = cached[1][verts]
        kernel_norm = A.norm(dim=1)
        sigma = e.heat_weighting.config.gaussian_std
        eps = e.heat_weighting.config.eps
        # Keep the geometric bound independent of the training TF32 setting.
        src = state.embedding.detach().double()
        src_sq = src.square().sum(1)
        centers = support.face_centroids[visible]
        center_sq = centers.square().sum(1)
        radii = support.face_radii[visible]
        ep = m.thresholds.detach().float()[:, None]
        sh = m.sharpnesses.detach().float()[:, None]
        y0 = torch.sigmoid(-sh*ep)
        den = torch.sigmoid(sh*(1-ep))-y0+1e-8
        # Bound the temporary FP64 distance matrix to the old FP32 byte budget.
        chunk = max(1, max_elements // (2*max(1, n)))
        keys = []
        for begin in range(0, len(visible), chunk):
            sl = slice(begin, begin+chunk)
            loc = local[sl]
            peak = torch.maximum(torch.maximum(heat[:, loc[:, 0]], heat[:, loc[:, 1]]), heat[:, loc[:, 2]])
            margin = torch.maximum(torch.maximum(vertex_norm[loc[:, 0]], vertex_norm[loc[:, 1]]), vertex_norm[loc[:, 2]])
            peak = (peak + 2**-8*kernel_norm[:, None]*margin[None, :]).clamp_min_(0)
            # Retain the cancellation margin and the original FP32 weight filter.
            d2 = src_sq[:, None] + center_sq[None, sl]
            d2.addmm_(src, centers[sl].T, beta=1-1e-5, alpha=-2).clamp_min_(0)
            near = (d2.sqrt_() - radii[None, sl]).clamp_min_(0).float()
            response = peak*torch.exp(-(near*near+eps)/(2*sigma*sigma))
            weight = ((torch.sigmoid(sh*(response-ep))-y0)/den).clamp_(0, 1)
            keep = weight >= floor
            if radius is not None:
                keep &= near <= radius
            face, kernel = torch.nonzero(keep.T, as_tuple=True)        # face-major, kernel ascending
            keys.append(visible[sl][face]*n + kernel)
        return torch.cat(keys) if keys else visible.new_empty(0)

    def _interpolate_embedding(self, vertices, bary):
        return (self.eigen._iso_embeddings[vertices] * bary[:, :, None]).sum(1)

    def _chunk(self, vertices, kernels, gi, gw, decay, phi, normalizer, source):
        # Contract the four-grid spectral mixture at each triangle corner.
        # Streaming the three corners bounds the large [pairs,4,modes] gather.
        e = self.eigen
        heat = []
        grid_ids = gi[kernels]
        for i in range(3):
            raw = e._eigen_vec_knn[grid_ids, vertices[:, i, None]]
            mixed = (raw*gw[kernels, :, None]).sum(1)
            heat.append((decay[kernels]*mixed*phi[kernels]).sum(-1)/normalizer[kernels])
        delta = e._iso_embeddings[vertices].double()-source[kernels, None, :].double()
        metric = torch.stack([(delta[:, i]*delta[:, j]).sum(-1)
            for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))], 1)
        return torch.stack(heat, 1), metric.to(phi.dtype)


    def coefficients(self, mapping, state=None, *, topology=None):
        """Fresh tensors with gradients to location, angle, scale and time.

        Diffusion time is a configuration constant in original HKTex. Passing
        a live diffusion_time to sources() enables its mathematical derivative
        without silently adding a new learned parameter to the original model.
        topology (a ResidentTopology) shares immutable scene indices; state and
        outputs remain fresh. A stale snapshot is rejected rather than silently reused.
        """
        state = self.sources() if state is None else state
        device = state.phi.device
        with torch.profiler.record_function('spectral::coefficient_topology_inputs') if self.profile else nullcontext():
            if topology is None or not topology.matches(mapping, self.mesh, self.eigen._iso_embeddings, device):
                raise ValueError('Coefficient topology changed; rebuild the snapshot')
            vertices, kernels = topology.vertices, topology.coefficient_kernels
        if not len(kernels):
            return state.phi.new_empty((0, 3)), state.phi.new_empty((0, 6))
        if self.coefficient_backend == 'triton':
            from hktex_splatting.modules.spectral_heat_coefficients import fused_coefficients
            with torch.profiler.record_function('spectral::fused_coefficients') if self.profile else nullcontext():
                return fused_coefficients(vertices, kernels, state, self.eigen,
                    layout=getattr(self,'coefficient_layout','serial'), profile=self.profile)
        hs, ms = [], []
        for begin in range(0, len(kernels), self.pair_chunk):
            sl = slice(begin, begin+self.pair_chunk)
            args = (vertices[sl], kernels[sl], state.grid_ids, state.grid_weights,
                    state.decay, state.phi, state.normalizer, state.embedding)
            if self.checkpoint_chunks and torch.is_grad_enabled():
                kwargs = {}
                if self.profile:
                    kwargs['context_fn'] = lambda: (
                        torch.profiler.record_function('spectral::chunk_forward'),
                        torch.profiler.record_function('spectral::chunk_recompute'))
                h, g = checkpoint(self._chunk, *args, use_reentrant=False, **kwargs)
            else:
                h, g = self._chunk(*args)
            hs.append(h)
            ms.append(g)
        return torch.cat(hs), torch.cat(ms)
