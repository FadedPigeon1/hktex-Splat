"""Connect HKS splatting and material lighting to PyTorch autograd.

The splat adjoint differentiates RGB (and any raw material channels, [P, C])
through the selected contributions into
heat, distance coefficients, colors and filters. Visibility and contribution
membership are fixed for that backward pass. The forward lives in
rendering.heat_kernel_splatting._HybridSplat.
"""
import torch
import triton
from torch.autograd.function import once_differentiable

from hktex_splatting.triton import splat_reconstruction as runtime_kernels


class _MaterialLighting(torch.autograd.Function):
    """First-order albedo adjoint for fixed-geometry analytic lighting."""
    @staticmethod
    def forward(ctx, albedo, normals, view, mode, direction, ambient, intensity, roughness, specular):
        ctx.set_materialize_grads(False)
        output = torch.empty_like(albedo)
        save_multiplier = ctx.needs_input_grad[0]
        # Triton specializes out the multiplier write during inference.
        multiplier = albedo.new_empty((len(albedo),)) if save_multiplier else output
        if len(albedo):
            runtime_kernels.material_lighting_forward[(triton.cdiv(len(albedo), 128),)](
                albedo, normals, view, output, multiplier, len(albedo), *direction,
                ambient, intensity, roughness**4, specular, mode == 'ggx',
                save_multiplier, 128, num_warps=4, enable_fp_fusion=False)
        if save_multiplier:
            ctx.save_for_backward(albedo, multiplier)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        if grad is None:
            return (None,)*9
        albedo, multiplier = ctx.saved_tensors
        result = torch.empty_like(albedo)
        if len(albedo):
            runtime_kernels.material_lighting_backward[(triton.cdiv(albedo.numel(), 256),)](
                albedo, multiplier, grad.contiguous(), result, len(albedo), 256,
                num_warps=4, enable_fp_fusion=False)
        return result, None, None, None, None, None, None, None, None


def material_lighting(albedo, normals, view, mode, direction, ambient, intensity, roughness, specular):
    """Fused shader; callers validate CUDA float32/fixed geometry before dispatch."""
    return _MaterialLighting.apply(albedo.contiguous(), normals.contiguous(), view.contiguous(),
        mode, tuple(float(x) for x in direction), float(ambient), float(intensity),
        float(roughness), float(specular))


class _Splat(torch.autograd.Function):
    """Fused adjoint of the selected spectral contributions; subclasses supply forward."""
    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        heat, metric, colors, base, epsilon, sharpness, se, sw, kernels, bary, ids = ctx.saved_tensors
        inputs = (heat, metric, colors, base, epsilon, sharpness)
        needs = ctx.needs_input_grad[:6]
        need_heat, need_metric, need_colors, need_base, need_epsilon, need_sharpness = needs
        gradients = [
            torch.zeros_like(tensor) if needed else None
            for tensor, needed in zip(inputs, needs)
        ]
        n = ids.numel()
        if not n or all(value is None for value in gradients):
            return (*gradients, None, None, None, None, None, None)

        # Each missing output is disabled by a compile-time flag. Borrow its
        # input pointer instead of allocating a tensor that is never accessed.
        gh, gm, gc, gb, ge, gs = (g if g is not None else t for g, t in zip(gradients, inputs))
        grad = grad.contiguous()
        pair_count = kernels.numel()
        if not getattr(ctx, 'fused_backward', False):
            raise RuntimeError('Only the fused splat backward is supported')
        sigma, eps, _ = ctx.recipe
        runtime_kernels.splat_backward[(n,)](
            se, sw, bary, kernels, heat, metric, epsilon, sharpness, colors, base,
            ids, grad, gh, gm, ge, gs, gc, gb, pair_count, 32,
            sigma, eps, need_heat, need_metric, need_epsilon, need_sharpness, need_colors, need_base,
            colors.shape[1], 3, num_warps=1, enable_fp_fusion=False)
        return (*gradients, None, None, None, None, None, None)
