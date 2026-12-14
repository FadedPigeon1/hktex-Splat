"""Per-kernel material channels (--material-channels) for native HKTex and HKS fields.

With K requested channels both fields output [P, 3+K] per pixel/sample:

    [:, :3]  base colour, exactly as the RGB field (clamped to [0, 1])
    [:, 3:]  raw, UNCONSTRAINED material channels in the flag's order

Each channel is mean + sum_i(w_i * residual_i) / max(sum_i w_i, 1) over the same
selected kernels and weights as the colour (selection is channel independent).

Hook point (both backends): immediately before shade_batch, split_material()
stores the raw channels in the batch dict and returns the 3-channel base colour:

    batch['material_raw']       [P, K] float32, differentiable, raw (no activation)
    batch['material_channels']  tuple of names, e.g. ('roughness', 'metallic')

The same dict object is what the inherited loop then passes to compute_loss(...,
data=batch), so loss and shading code read it there. The shading side applies its
own activation; raw_init() uses LearnedLighting's gauge (sigmoid; roughness mapped
to [ROUGHNESS_MIN, ROUGHNESS_MAX]), so value = lo + (hi-lo)*sigmoid(raw).
Without the flag (K=0) nothing is added and every output stays RGB.

View-dependent colour (--view-dependence sh1|sh2, photo runs without lighting) uses the
same mechanism: 3 (sh1) or 8 (sh2) real spherical-harmonic coefficients per colour,
channels vd_<k>_<r|g|b>, initialised to 0 (view-independent start). The rendered colour
is base + sum_k Y_k(d) * c_k with d the unit direction from the camera to the surface
point (the 3DGS convention), applied in shade_batch for lighting mode 'none'.
"""
import math

CHANNELS = ('roughness', 'metallic', 'specular')
VIEW_DEPENDENCE = {'sh1': 3, 'sh2': 8}   # SH basis functions beyond the constant term
MODEL_TYPE = 'hktex-splatting.material-heat-kernel-texture-knn'
# Validation gates only: fixed pseudo-target for the raw channels so their
# forward values and VJPs are compared like RGB (zero gradient otherwise).
GATE_TARGET = 1.0


def parse_channels(text):
    """'roughness,metallic' -> ('roughness', 'metallic'); '' -> ()."""
    names = tuple(part.strip() for part in (text or '').split(',') if part.strip())
    if len(set(names)) != len(names) or any(name not in CHANNELS for name in names):
        raise ValueError('--material-channels takes distinct names from '+','.join(CHANNELS))
    return names


def view_channels(mode):
    """'sh1' -> ('vd_0_r', 'vd_0_g', 'vd_0_b', ..., 'vd_2_b'); 'off'/None -> ()."""
    if mode in (None, 'off'):
        return ()
    return tuple('vd_%d_%s' % (k, c) for k in range(VIEW_DEPENDENCE[mode]) for c in 'rgb')


def is_view_channel(name):
    """True for view-dependent SH colour channels (vd_*)."""
    return name.startswith('vd_')


def valid_channel(name):
    """True for a material channel or a vd_* channel up to sh2."""
    return name in CHANNELS or (is_view_channel(name) and name in view_channels('sh2'))


def sh_basis(d, count):
    """Real SH basis without the constant term, 3DGS constants and signs: [P, count]."""
    x, y, z = d.unbind(-1)
    c1 = 0.4886025119029199
    basis = [-c1*y, c1*z, -c1*x]
    if count > 3:
        xx, yy, zz = x*x, y*y, z*z
        basis += [1.0925484305920792*x*y, -1.0925484305920792*y*z, 0.31539156525252005*(2*zz-xx-yy),
                  -1.0925484305920792*x*z, 0.5462742152960396*(xx-yy)]
    import torch
    return torch.stack(basis[:count], -1)


def view_dependent_colour(base, raw, names, view):
    """base [P,3] + sum_k Y_k(d) c_k; raw [P,K] holds the vd_* channels (k-major, rgb)."""
    import torch
    index = [i for i, name in enumerate(names) if is_view_channel(name)]
    if not index:
        return base
    count = len(index)//3
    coefficients = raw[:, index].reshape(len(raw), count, 3)
    d = -view/torch.linalg.vector_norm(view, dim=-1, keepdim=True).clamp_min(1e-12)   # camera -> point
    return base + (sh_basis(d.to(coefficients), count)[..., None]*coefficients).sum(1)


def channel_range(name):
    """(low, high) value range of a material channel."""
    if name == 'roughness':
        from hktex_splatting.training.principled import ROUGHNESS_MIN, ROUGHNESS_MAX
        return ROUGHNESS_MIN, ROUGHNESS_MAX
    return 0., 1.


def raw_init(name, value):
    """Logit of an init value in LearnedLighting.enable_material's gauge (same 1e-3 clamp)."""
    lo, hi = channel_range(name)
    u = min(max((float(value)-lo)/(hi-lo), 1e-3), 1-1e-3)
    return math.log(u/(1-u))


def config_overrides(names, init_values):
    """OmegaConf dot-list for the native model; empty for K=0 (config unchanged)."""
    if not names: return []
    init = [0. if is_view_channel(name) else raw_init(name, init_values[name]) for name in names]
    return ['trainer.model_type='+MODEL_TYPE, 'trainer.model.out_dim=%d' % (3+len(names)),
            'trainer.model.material_channels=['+','.join(names)+']',
            'trainer.model.material_init=['+','.join(repr(float(x)) for x in init)+']']


def split_material(prediction, data, model=None):
    """[P, 3+K] -> base colour [P, 3]; raw channels go to data['material_raw'].

    A [P, 3] prediction is returned unchanged and data is not touched.
    """
    if prediction.shape[-1] == 3:
        return prediction
    names = tuple(getattr(model, 'material_channels', ()))
    if prediction.shape[-1] != 3+len(names):
        raise ValueError('Prediction has %d channels; expected 3 + %d material channels'
                         % (prediction.shape[-1], len(names)))
    data['material_raw'] = prediction[..., 3:]
    data['material_channels'] = names
    return prediction[..., :3]


def gate_prediction(shaded, data):
    """Gate view of a forward: shaded RGB plus the raw material channels (if any)."""
    raw = data.get('material_raw')
    if raw is None or shaded.shape[-1] != 3:
        return shaded
    import torch
    return torch.cat((shaded, raw), -1)


def gate_target(colour, prediction):
    """Target matching gate_prediction: RGB target, then GATE_TARGET per material channel."""
    extra = prediction.shape[-1]-colour.shape[-1]
    if not extra:
        return colour
    import torch
    return torch.cat((colour, colour.new_full((*colour.shape[:-1], extra), GATE_TARGET)), -1)
