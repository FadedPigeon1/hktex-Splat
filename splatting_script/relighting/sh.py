"""Real spherical harmonics, order 2 (9 coefficients), shared by the relighting tools.

Contract used across splatting_script/relighting/ (all in the render/world space of
experiments/teapot_multiview, which is the raw space of the 2DGS-reconstructed mesh;
world +y is up):

* Sky radiance is band-limited:  L(w) = sum_k sky_sh[k] * Y_k(w),  sky_sh: [9, 3] (linear RGB).
* Lambertian outgoing radiance at a surface point x with normal n and albedo a:

      rgb = a * ( sum_k T_k(x) * sky_sh[k]
                  + sum_lights V_l(x) * max(0, n . w_l) * E_l(x) / pi )

  where T(x) [9] is the shadowed diffuse transfer *including* the 1/pi factor,
  i.e. T_k(x) = (1/pi) * integral over the hemisphere of V(x,w) max(0, n.w) Y_k(w) dw.
  Unshadowed, T_k = A_l * Y_k(n) / pi with A = (pi, 2pi/3, 2pi/3, 2pi/3, pi/4 x5).
  Directional light: E_l = irradiance (RGB) and w_l = direction *towards* the light.
  Point light: E_l = intensity (RGB) / d^2, w_l = (p_l - x)/d.
  V_l is the binary visibility of the light from x.

Functions accept numpy arrays or torch tensors of unit directions [..., 3].
"""
import math

C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2 = 1.0925484305920792
C3 = 0.31539156525252005
C4 = 0.5462742152960396
COSINE_LOBE = (math.pi,) + (2 * math.pi / 3,) * 3 + (math.pi / 4,) * 5


def _stack(parts, like):
    if hasattr(like, 'new_tensor'):
        import torch
        return torch.stack(parts, -1)
    import numpy as np
    return np.stack(parts, -1)


def sh_basis(d):
    """[..., 3] unit directions -> [..., 9] real SH values (l = 0, 1, 2)."""
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    one = x * 0 + 1
    return _stack([C0 * one, C1 * y, C1 * z, C1 * x,
                   C2 * x * y, C2 * y * z, C3 * (3 * z * z - 1), C2 * x * z, C4 * (x * x - y * y)], x)


def unshadowed_transfer(normals):
    """[..., 3] normals -> [..., 9] transfer T with the 1/pi factor (no occlusion)."""
    basis = sh_basis(normals)
    lobe = basis * 0
    for k, a in enumerate(COSINE_LOBE):
        lobe[..., k] = basis[..., k] * (a / math.pi)
    return lobe
