"""Native HKTex KNN texture with extra raw per-kernel material channels.

Subclass of the original HeatKernelTextureKNN (hktex/ is not edited). Selected
with trainer.model_type (see training/material_channels.config_overrides) and
trainer.model.out_dim = 3+K. The first 3 channels are the original RGB field
(same activation, PGD clamp and output clamp); channels 3.. are raw material:

  * colour_act (activations mode) and the PGD parameter clamp touch only RGB;
  * the output clamp to [0, 1] in diffuse_heat_kernels touches only RGB;
  * init: RGB/geometry/filters are drawn exactly as the 3-channel model (same RNG
    stream, out_dim=3 during _make_splats); material means = given raw logits,
    material residuals = 0 (no RNG draw).

Density control, optimizers and checkpoints are row-generic and need no change.
"""
from dataclasses import dataclass, field
from typing import List

import torch
import torch.nn as nn

import hktex
from hktex.modules.heat_kernel_texture_knn import HeatKernelTextureKNN
from hktex_splatting.training.material_channels import MODEL_TYPE, valid_channel

COLOUR_CHANNELS = 3


@hktex.register(MODEL_TYPE)
class MaterialHeatKernelTextureKNN(HeatKernelTextureKNN):
    @dataclass
    class Config(HeatKernelTextureKNN.Config):
        material_channels: List[str] = field(default_factory=list)
        material_init: List[float] = field(default_factory=list)  # raw values (logits)

    cfg: Config

    def configure(self, mesh, **kwargs):
        names = tuple(self.cfg.material_channels)
        if (self.cfg.out_dim != COLOUR_CHANNELS+len(names) or len(self.cfg.material_init) != len(names)
                or len(set(names)) != len(names) or not all(valid_channel(name) for name in names)):
            raise ValueError('Material texture needs out_dim = 3 + len(material_channels) and one init per channel')
        if self.cfg.out_net or self.cfg.normalize_colours:
            raise ValueError('Material channels require out_net=false and normalize_colours=false')
        self.material_channels = names
        super().configure(mesh, **kwargs)

    def _make_splats(self, mesh):
        out_dim = self.out_dim
        self.out_dim = COLOUR_CHANNELS
        try:
            super()._make_splats(mesh)
        finally:
            self.out_dim = out_dim
        extra = out_dim-COLOUR_CHANNELS
        if extra:
            mean = self._mean_colour.detach()
            residual = self._kernel_colours.detach()
            init = torch.tensor([list(self.cfg.material_init)], dtype=mean.dtype, device=mean.device)
            self._mean_colour = nn.Parameter(torch.cat((mean, init), 1))
            self._kernel_colours = nn.Parameter(torch.cat((residual, residual.new_zeros((len(residual), extra))), 1))

    @property
    def kernel_colours(self):
        if self.cfg.range_enforcement_type == 'pgd':
            return self._kernel_colours  # identity activation, as the original
        x = self._kernel_colours
        return torch.cat((self._colour_act(x[:, :COLOUR_CHANNELS]), x[:, COLOUR_CHANNELS:]), 1)

    @torch.no_grad()
    def clamp_parameters(self):
        self._sharpnesses.clamp_(min=10.0, max=200.0)
        self._thresholds.clamp_(min=0.3, max=1.0 - 1e-8)
        self._angles.clamp_(min=0, max=self._angle_scale)
        self._anisotropies.clamp_(min=1.0, max=200.0)
        rgb = self._kernel_colours[:, :COLOUR_CHANNELS]
        if self.cfg.allow_negative_colours:
            rgb.clamp_(min=-1.0, max=1.0)
        else:
            rgb.clamp_(min=0.0, max=1.0)
        self._mean_colour[:, :COLOUR_CHANNELS].clamp_(min=0.0, max=1.0)

    def diffuse_heat_kernels(self, eigalbo_interp, pts_info):
        """Original KNN reduction (verbatim) with the final clamp on RGB only."""
        pts_evecs = pts_info["albo_evecs"]
        pts_evals = pts_info["albo_evals"]
        pts_weights = pts_info["weights"]
        pts_indices = pts_info["indices"]

        P, K, _ = pts_evecs.shape
        knn_inner_k = self.cfg.knn_inner_k
        if knn_inner_k is None:
            knn_inner_k = K

        with torch.profiler.record_function("diffuse_heat"):
            heat_qk, heat_qk_norm = eigalbo_interp.diffuse_heat(
                pts_evals, pts_evecs, pts_indices, weights=pts_weights
            )
        diffused_diracs = heat_qk_norm if heat_qk_norm is not None else heat_qk

        if self.cfg.power_diffused_diracs != 1:
            diffused_diracs = diffused_diracs**self.cfg.power_diffused_diracs

        with torch.profiler.record_function("kernel_filter"):
            filtered = self.kernel_filter_func(
                diffused_diracs,
                epsilon=self.thresholds[pts_indices],
                sharpness=self.sharpnesses[pts_indices],
            )

        with torch.profiler.record_function("inner_knn_reduce"):
            kernel_colours_knn = self.kernel_colours[pts_indices]  # [P, K, D]
            colours = filtered.unsqueeze(-1) * kernel_colours_knn
            k_use = min(knn_inner_k, K)
            contribs, topk_local = filtered.topk(k=k_use, largest=True, dim=1)
            idx_exp = topk_local.unsqueeze(-1).expand(-1, -1, colours.size(-1))
            contrib_colours = torch.gather(colours, dim=1, index=idx_exp)
            colours = contrib_colours.sum(dim=1) / torch.clamp(
                contribs.sum(dim=1, keepdim=True), min=1.0
            )
            topk_global = torch.gather(pts_indices, dim=1, index=topk_local)
            kernel_contributions = None
            topk_kernel_idxs = topk_global.transpose(0, 1).unsqueeze(-1)
            topk_kernel_contribs = contribs.transpose(0, 1).unsqueeze(-1)

        colours = self._mean_colour + colours
        colours = torch.cat((colours[:, :COLOUR_CHANNELS].clamp(min=0.0, max=1.0),
                             colours[:, COLOUR_CHANNELS:]), 1)
        return colours, kernel_contributions, topk_kernel_idxs, topk_kernel_contribs
