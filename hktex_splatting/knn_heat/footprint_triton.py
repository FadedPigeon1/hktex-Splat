"""Fused footprint threshold for KernelSurfaceSupport.select_footprint.

Given the float64 GEMM dot = C @ E^T, one pass computes, per (face T, kernel s),

    hit = (center_sq[T] + norms[s]) + (-2) * dot[T, s]  <=  reach_sq[T]

which is the original addmm_(beta=1, alpha=-2) epilogue value: -2*dot is exact,
so fl(base - 2 dot) is the same with or without FMA contraction. It replaces the
float64 base matrix, the in-place addmm read-modify-write, the clamp and the
compare (four [faces, kernels] float64 passes) with one read and a 1-byte write.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _footprint_threshold(DOT, CS, RS, EN, OUT, F, N, BF: tl.constexpr, BN: tl.constexpr):
    rf = tl.program_id(0)*BF + tl.arange(0, BF)
    rn = tl.program_id(1)*BN + tl.arange(0, BN)
    mf = rf < F
    mn = rn < N
    mask = mf[:, None] & mn[None, :]
    offs = rf[:, None].to(tl.int64)*N + rn[None, :]
    dot = tl.load(DOT + offs, mask, 0.)
    cs = tl.load(CS + rf, mf, 0.)
    rs = tl.load(RS + rf, mf, -1.)
    en = tl.load(EN + rn, mn, 0.)
    dist = (cs[:, None] + en[None, :]) + (-2.)*dot
    tl.store(OUT + offs, (dist <= rs[:, None]).to(tl.uint8), mask)


def footprint_threshold(dot, center_sq, reach_sq, norms):
    """Bool [F, N] footprint mask from a contiguous float64 dot matrix."""
    f, n = dot.shape
    out = torch.empty((f, n), dtype=torch.uint8, device=dot.device)
    bf, bn = 8, 256
    _footprint_threshold[(triton.cdiv(f, bf), triton.cdiv(n, bn))](
        dot, center_sq.contiguous(), reach_sq.contiguous(), norms.contiguous(), out,
        f, n, BF=bf, BN=bn, num_warps=4)
    return out.view(torch.bool)
