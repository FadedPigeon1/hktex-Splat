"""Connect the Triton spectral heat kernels to PyTorch autograd.

Source preparation interpolates the fixed spectral archive at the current
kernel locations, angles and anisotropies. For each supported kernel–triangle
pair, coefficient evaluation produces three corner heat values and six
inner products for the distance calculation. The custom adjoints propagate
first-order gradients back to the live source parameters.
"""
from contextlib import nullcontext
import torch
from torch.autograd.function import once_differentiable
import triton
from hktex_splatting.triton import spectral_heat_coefficients as coefficient_gpu


class _SourceGrid(torch.autograd.Function):
    """Preserve native bilinear cell routing and floating angle/scale derivatives."""
    @staticmethod
    def forward(ctx, rot, axis, angle, scale, logarithmic, rot_major, eps, clamp):
        n = len(angle)
        gi = torch.empty((n, 4), dtype=torch.int64, device=angle.device)
        gw = angle.new_empty((n, 4))
        constants = (len(rot), len(axis), logarithmic, rot_major, eps, clamp)
        if n:
            coefficient_gpu.source_grid_forward[(triton.cdiv(n, 128),)](
                rot, axis, angle, scale, gi, gw, n, *constants, 128,
                num_warps=4, enable_fp_fusion=False)
        ctx.mark_non_differentiable(gi)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(rot, axis, angle, scale, gi)
        ctx.constants = constants
        return gi, gw

    @staticmethod
    @once_differentiable
    def backward(ctx, _, grad):
        if grad is None:
            return (None,)*8
        rot, axis, angle, scale, gi = ctx.saved_tensors
        needs = ctx.needs_input_grad[2:4]
        ga = torch.empty_like(angle) if needs[0] else None
        gs = torch.empty_like(scale) if needs[1] else None
        if len(angle) and any(needs):
            coefficient_gpu.source_grid_backward[(triton.cdiv(len(angle), 128),)](
                rot, axis, angle, scale, gi, grad.contiguous(),
                ga if ga is not None else angle, gs if gs is not None else scale,
                len(angle), *ctx.constants, *needs, 128, num_warps=4, enable_fp_fusion=False)
        return None, None, ga, gs, None, None, None, None


def fused_source_grid(rot, axis, angle, scale, *, scale_map='log1p',
                      grid_layout='rot_major', eps=1e-10, clamp_unit=True):
    """Four native bilinear orientation/anisotropy grid weights for current sources."""
    if scale_map not in ('log1p', 'identity') or grid_layout not in ('rot_major', 'scale_major'):
        raise ValueError('Unsupported source grid mapping/layout')
    if (rot.ndim != 1 or axis.ndim != 1 or min(len(rot), len(axis)) < 2 or
            angle.ndim != 1 or angle.shape != scale.shape):
        raise ValueError('Invalid source grid axes or angle/scale shapes')
    if any(t.dtype != torch.float32 or t.device != angle.device for t in (rot, axis, angle, scale)):
        raise ValueError('Source grid requires float32 tensors on one device')
    if rot.requires_grad or axis.requires_grad:
        raise ValueError('Spectral grid axes must remain fixed')
    return _SourceGrid.apply(*(t.contiguous() for t in (rot, axis, angle, scale)),
        scale_map == 'log1p', grid_layout == 'rot_major', eps, clamp_unit)


class _SourceState(torch.autograd.Function):
    """Fuse current source gathers and their first-order floating-input adjoints."""
    @staticmethod
    def forward(ctx, vertices, bary, gi, gw, time, evals, evecs, embedding, eps, profile):
        n, modes, dim = len(vertices), evecs.shape[-1], embedding.shape[-1]
        decay = bary.new_empty((n, modes))
        phi = torch.empty_like(decay)
        norm = bary.new_empty(n)
        source = bary.new_empty((n, dim))
        constants = (modes, dim, *evals.stride(), *evecs.stride(), *embedding.stride(),
                     triton.next_power_of_2(modes), triton.next_power_of_2(dim), time.stride(0))
        if n:
            coefficient_gpu.source_forward[(n,)](vertices, bary, gi, gw, time,
                evals, evecs, embedding, decay, phi, norm, source, *constants, eps,
                num_warps=4, enable_fp_fusion=False)
        ctx.set_materialize_grads(False)
        bary_grad, grid_grad, time_grad = (ctx.needs_input_grad[i] for i in (1, 3, 4))
        nondifferentiable = []
        if not (grid_grad or time_grad):
            nondifferentiable.append(decay)
        if not (bary_grad or grid_grad):
            nondifferentiable.append(phi)
        if not (bary_grad or grid_grad or time_grad):
            nondifferentiable.append(norm)
        if not bary_grad:
            nondifferentiable.append(source)
        if nondifferentiable:
            ctx.mark_non_differentiable(*nondifferentiable)
        ctx.save_for_backward(vertices, bary, gi, gw, time, evals, evecs, embedding, decay, phi)
        ctx.constants = constants
        ctx.profile = profile
        return decay, phi, norm, source

    @staticmethod
    @once_differentiable
    def backward(ctx, gd, gp, gn, gz):
        vertices, bary, gi, gw, time, evals, evecs, embedding, decay, phi = ctx.saved_tensors
        needs = tuple(ctx.needs_input_grad[i] for i in (1, 3, 4))
        grads = [torch.empty_like(t) if need else None for t, need in zip((bary, gw, time), needs)]
        if len(vertices) and any(needs):
            # Compile-time masks disable accesses to absent gradients.
            incoming = tuple(g.contiguous() if g is not None else bary for g in (gd, gp, gn, gz))
            scope = ctx.profile.stage('backward::spectral_source') if hasattr(ctx.profile, 'stage') else nullcontext()
            with scope:
                coefficient_gpu.source_backward[(len(vertices),)](vertices, bary, gi, gw, time,
                    evals, evecs, embedding, decay, phi, *incoming,
                    *(g if g is not None else bary for g in grads), *ctx.constants,
                    *(g is not None for g in (gd, gp, gn, gz)), *needs,
                    num_warps=4, enable_fp_fusion=False)
        return None, grads[0], None, grads[1], grads[2], None, None, None, None, None


def fused_source_state(vertices, bary, gi, gw, time, eigen, *, profile=False):
    """Fresh decay/phi/normalizer/embedding with gradients to barycentrics, grid weights and time.

    Fixed spectral assets are borrowed, never copied or differentiated. Integer
    grid/face selection follows the existing native policy. Higher derivatives
    are unsupported, like the downstream fused coefficients.
    """
    n = len(vertices)
    evals, evecs, embedding = eigen._eigen_val_knn, eigen._eigen_vec_knn, eigen._iso_embeddings
    if (vertices.shape != (n, 3) or bary.shape != (n, 3) or gi.shape != (n, 4) or
            gw.shape != (n, 4) or time.shape != (n,)):
        raise ValueError('Invalid live source geometry/grid/time shapes')
    if any(t.dtype != torch.float32 or t.device != bary.device for t in (bary, gw, time, evals, evecs, embedding)):
        raise ValueError('Fused source preparation requires float32 tensors on one device')
    if any(t.requires_grad for t in (evals, evecs, embedding)):
        raise ValueError('Spectral assets must remain fixed')
    if any(t.dtype not in (torch.int32, torch.int64) or t.device != bary.device for t in (vertices, gi)):
        raise ValueError('Source/grid indices must be integer tensors on the source device')
    # The usual fixed diffusion time is a stride-zero view. Read it directly.
    return _SourceState.apply(vertices.contiguous(), bary.contiguous(), gi.contiguous(), gw.contiguous(),
        time, evals, evecs, embedding, eigen.knn_heat.config.eps, profile)


class _Coefficients(torch.autograd.Function):
    """Connect fused corner heat/Gram kernels to first-order source-parameter gradients."""
    @staticmethod
    def forward(ctx, vertices, kernels, gi, gw, decay, phi, norm, source, evec, embedding, parallel, profile):
        pairs = kernels.numel()
        heat = phi.new_empty((pairs, 3))
        metric = phi.new_empty((pairs, 6))
        modes, dim = phi.shape[1], source.shape[1]
        constants = (modes, dim, *evec.stride(), *embedding.stride(),
                     triton.next_power_of_2(modes), triton.next_power_of_2(dim))
        if pairs:
            forward = (coefficient_gpu.coefficients_forward_parallel if parallel
                       else coefficient_gpu.coefficients_forward)
            forward[(pairs,)](
                vertices, kernels, gi, gw, decay, phi, norm, source,
                evec, embedding, heat, metric, *constants,
                num_warps=4, enable_fp_fusion=False)
        ctx.set_materialize_grads(False)
        nondifferentiable = []
        if not any(ctx.needs_input_grad[3:7]):
            nondifferentiable.append(heat)
        if not ctx.needs_input_grad[7]:
            nondifferentiable.append(metric)
        if nondifferentiable:
            ctx.mark_non_differentiable(*nondifferentiable)
        ctx.save_for_backward(vertices, kernels, gi, gw, decay, phi, norm, source, evec, embedding, heat)
        ctx.constants = constants
        ctx.profile = profile
        return heat, metric

    @staticmethod
    @once_differentiable
    def backward(ctx, gh, gm):
        vertices, kernels, gi, gw, decay, phi, norm, source, evec, embedding, heat = ctx.saved_tensors
        tensors = (gw, decay, phi, norm, source)
        needs = tuple(needed and (gh is not None if i < 4 else gm is not None)
                      for i, needed in enumerate(ctx.needs_input_grad[3:8]))
        gradients = [torch.zeros_like(t) if needed else None for t, needed in zip(tensors, needs)]
        if kernels.numel() and any(needs):
            # Unused arguments are masked at compile time, so no dummy tensors
            # need to be allocated for an absent gradient.
            pointers = [g if g is not None else heat for g in gradients]
            gh_pointer = gh.contiguous() if gh is not None else heat
            gm_pointer = gm.contiguous() if gm is not None else heat
            # The measured A100 layout covers the common 256-mode/64-D recipe.
            tuned = (phi.is_cuda and ctx.constants[:2] == (256, 64)
                     and torch.cuda.get_device_capability(phi.device) == (8, 0))
            scope = ctx.profile.stage('backward::triangle_coefficients') if hasattr(ctx.profile, 'stage') else (
                torch.profiler.record_function('spectral::fused_backward'))
            with scope:
                coefficient_gpu.coefficients_backward[(kernels.numel(),)](
                    vertices, kernels, gi, gw, decay, phi, norm, source, evec, embedding,
                    heat, gh_pointer, gm_pointer, *pointers, *ctx.constants, *needs,
                    gh is not None, gm is not None, num_warps=2 if tuned else 4, enable_fp_fusion=False)
        return None, None, None, *gradients, None, None, None, None


# Warps per program for the shared layout, measured on an A100 at 256 modes/64-D
# (one warp per (kernel, vertex) or pair keeps far more programs resident).
SHARED_WARPS = dict(heat=1, metric=1, heat_backward=2)
SHARED_PER_PROGRAM = dict(heat=4, metric=4)
SHARED_BACKWARD_CHUNK = 32


class _SharedCoefficients(torch.autograd.Function):
    """Corner heats evaluated once per unique (kernel, vertex), then gathered per pair.

    Heat is a per-vertex quantity, and neighbouring triangles share vertices, so
    serial evaluation re-reads the same 4x256 spectral rows about six times. The
    per-vertex arithmetic equals one corner of coefficients_forward. The
    distance metric stays per pair. The backward sums each vertex's corner
    adjoints first, then runs one segmented spectral adjoint per kernel over
    its unique vertices (vertex_heat_backward_segmented).
    """
    @staticmethod
    def forward(ctx, vertices, kernels, gi, gw, decay, phi, norm, source, evec, embedding, profile):
        pairs = kernels.numel()
        modes, dim = phi.shape[1], source.shape[1]
        heat_constants = (modes, *evec.stride(), triton.next_power_of_2(modes))
        metric_constants = (dim, *embedding.stride(), triton.next_power_of_2(dim))
        nv = embedding.shape[0]
        # Narrow only the sort keys. Keep int64 for spectral archive addressing.
        key_dtype = torch.int32 if len(phi)*nv <= 2**31 else torch.int64
        keys = (kernels.to(key_dtype)*nv)[:, None]+vertices.to(key_dtype)
        unique, inverse = torch.unique(keys.reshape(-1), sorted=True, return_inverse=True)
        unique = unique.long()
        kk, kv = unique//nv, unique % nv
        vheat = phi.new_empty(len(unique))
        metric = phi.new_empty((pairs, 6))
        if len(unique):
            # Keys are kernel-major (the backward needs that); evaluate them vertex-major.
            order = torch.sort(kv.to(torch.int32), stable=True).indices
            step = SHARED_PER_PROGRAM['heat']
            coefficient_gpu.vertex_heat_forward[(triton.cdiv(len(unique), step),)](order, kk, kv, gi, gw,
                decay, phi, norm, evec, vheat, len(unique), *heat_constants, step,
                num_warps=SHARED_WARPS['heat'], enable_fp_fusion=False)
            step = SHARED_PER_PROGRAM['metric']
            coefficient_gpu.metric_forward[(triton.cdiv(pairs, step),)](vertices, kernels, source, embedding,
                metric, pairs, *metric_constants, step, num_warps=SHARED_WARPS['metric'], enable_fp_fusion=False)
        heat = vheat[inverse].view(pairs, 3)
        ctx.set_materialize_grads(False)
        nondifferentiable = []
        if not any(ctx.needs_input_grad[3:7]):
            nondifferentiable.append(heat)
        if not ctx.needs_input_grad[7]:
            nondifferentiable.append(metric)
        if nondifferentiable:
            ctx.mark_non_differentiable(*nondifferentiable)
        ctx.save_for_backward(vertices, kernels, gi, gw, decay, phi, norm, source, evec, embedding,
                              kk, kv, inverse, vheat)
        ctx.constants = (heat_constants, (modes, dim, *evec.stride(), *embedding.stride(),
                         triton.next_power_of_2(modes), triton.next_power_of_2(dim)))
        ctx.profile = profile
        return heat, metric

    @staticmethod
    @once_differentiable
    def backward(ctx, gh, gm):
        (_, kernels, gi, gw, decay, phi, norm, source, evec, embedding,
         kk, kv, inverse, vheat) = ctx.saved_tensors
        tensors = (gw, decay, phi, norm, source)
        needs = tuple(needed and (gh is not None if i < 4 else gm is not None)
                      for i, needed in enumerate(ctx.needs_input_grad[3:8]))
        gradients = [torch.zeros_like(t) if needed else None for t, needed in zip(tensors, needs)]
        heat_constants, pair_constants = ctx.constants
        scope = ctx.profile.stage('backward::triangle_coefficients') if hasattr(ctx.profile, 'stage') else (
            torch.profiler.record_function('spectral::shared_backward'))
        with scope:
            has_gh = any(needs[:4])
            if len(kk) and (has_gh or needs[4]):
                gvh = vheat.new_zeros(len(kk)) if has_gh else vheat
                ga = vheat.new_zeros(len(kk), dtype=torch.float64) if needs[4] else vheat
                block = 128
                coefficient_gpu.scatter_corner_adjoints[(triton.cdiv(kernels.numel(), block),)](inverse,
                    gh.contiguous() if has_gh else vheat, gm.contiguous() if needs[4] else vheat, gvh, ga,
                    kernels.numel(), has_gh, needs[4], block, num_warps=4)
                pointers = [g if g is not None else vheat for g in gradients[:4]]
                gs = gradients[4] if needs[4] else vheat
                # Unique keys are kernel-major, so each kernel owns one contiguous range.
                # Lower bounds also cover empty kernels without histogram atomics.
                boundaries = torch.arange(len(phi)+1, device=phi.device)
                offsets = torch.searchsorted(kk, boundaries)
                _, dim, _, _, _, is0, is1, _, bd = pair_constants
                coefficient_gpu.vertex_heat_backward_segmented[(len(phi),)](offsets, kv, gi, gw,
                    decay, phi, norm, evec, vheat, gvh, *pointers, ga, source, embedding, gs,
                    *heat_constants, *needs[:4], dim, is0, is1, bd, has_gh, needs[4], SHARED_BACKWARD_CHUNK,
                    num_warps=SHARED_WARPS['heat_backward'], enable_fp_fusion=False)
        return None, None, None, *gradients, None, None, None


def fused_coefficients(vertices, kernels, state, eigen, *, layout='serial', profile=False):
    """Exact same intrinsic formulation; float32 outputs, first-order gradients.

    Floating-point reduction order can differ from eager PyTorch. The spectral
    archive/embedding are fixed, as in native HKTex. Their gradients and higher
    derivatives are explicitly unsupported.
    """
    if layout not in ('serial', 'parallel', 'shared'):
        raise ValueError('Unknown coefficient layout')
    tensors = (state.grid_weights, state.decay, state.phi, state.normalizer,
               state.embedding, eigen._eigen_vec_knn, eigen._iso_embeddings)
    if any(t.dtype != torch.float32 or t.device != state.phi.device for t in tensors):
        raise ValueError('Fused coefficients require float32 tensors on one device')
    if state.phi.ndim != 2 or state.embedding.ndim != 2 or not state.phi.shape[1] or not state.embedding.shape[1]:
        raise ValueError('Expected nonempty spectral and embedding dimensions')
    for t in (vertices,kernels,state.grid_ids):
        if t.device != state.phi.device or t.dtype not in (torch.int32,torch.int64):
            raise ValueError('Topology/grid indices must be integers on the source-state device')
    if (eigen._eigen_vec_knn.ndim != 3 or eigen._eigen_vec_knn.shape[2] != state.phi.shape[1]
        or eigen._iso_embeddings.ndim != 2 or eigen._iso_embeddings.shape[1] != state.embedding.shape[1]):
        raise ValueError('Spectral archive/embedding dimensions differ from the live state')
    if eigen._eigen_vec_knn.requires_grad or eigen._iso_embeddings.requires_grad:
        raise ValueError('Spectral archive/mesh embedding must be fixed')
    if state.grid_ids.shape != (state.phi.shape[0], 4) or state.grid_weights.shape != state.grid_ids.shape:
        raise ValueError('Expected the native four-grid source interpolation')
    if state.phi.shape != state.decay.shape or state.normalizer.shape != (state.phi.shape[0],):
        raise ValueError('Invalid live source-state shapes')
    if vertices.shape != (kernels.numel(), 3) or state.embedding.shape[0] != state.phi.shape[0]:
        raise ValueError('Invalid coefficient/source geometry')
    if layout == 'shared':
        return _SharedCoefficients.apply(vertices.contiguous(), kernels.contiguous(), state.grid_ids.contiguous(),
            *(t.contiguous() for t in tensors[:5]), eigen._eigen_vec_knn, eigen._iso_embeddings, profile)
    return _Coefficients.apply(vertices.contiguous(), kernels.contiguous(), state.grid_ids.contiguous(),
        *(t.contiguous() for t in tensors[:5]), eigen._eigen_vec_knn, eigen._iso_embeddings, layout=='parallel', profile)
