"""Prepare coefficient indices and reference dispatch for HKS.

ResidentTopology maps each supported kernel–triangle pair to the triangle's
three vertex IDs. ResidentDispatchGeometry holds face/tile counts for the
fixed layout.
"""

import torch

from hktex_splatting.rendering.gpu_dispatch import DeviceDispatchGeometry


class ResidentDispatchGeometry(DeviceDispatchGeometry):
    """Cache fixed GPU triangle layout shared by HKS and its validation reference."""
    def __init__(self, geometry):
        if max(geometry.face_count, geometry.face_ids.numel(), len(geometry._layout.patch_faces)) >= 2**31:
            raise ValueError('Resident geometry requires int32-indexable faces, pixels and patches')
        super().__init__(geometry)
        self.pixel_counts_device = torch.tensor(self.pixel_counts, device=geometry.bary.device)
        self._pixel_counts = self.pixel_counts_device
        self._pixel_version = self.pixel_counts_device._version

    def valid(self):
        """Base validity plus unchanged device pixel counts."""
        return (self.pixel_counts_device is self._pixel_counts and
                self.pixel_counts_device._version == self._pixel_version and super().valid())


class ResidentTopology:
    """Build spectral coefficient indices for ordered kernel-triangle support."""
    def __init__(self, support, mesh, embedding):
        self.support, self.mesh, self.embedding = support, mesh, embedding
        self.scene_kernels = support.kernels
        self.coefficient_kernels = support.kernels.long()
        # index_select consumes the packed int32 face IDs directly. Retain
        # int64 vertex IDs for addressing the spectral archive in the kernels.
        self.vertices = mesh.faces.index_select(0, support.entry_faces).long()
        self._fixed = (mesh.faces, mesh.verts, embedding)
        self._fixed_versions = tuple(t._version for t in self._fixed)
        self._buffers = (support.counts, support.offsets, support.kernels, support.entry_faces,
                         self.coefficient_kernels, self.vertices)
        self._versions = tuple(t._version for t in self._buffers)

    def matches(self, mapping, mesh, embedding, device):
        """True if built for this unmodified support, mesh, embedding and device."""
        requested = torch.device(device)
        return (mapping is self.support and mesh is self.mesh and embedding is self.embedding and
                mapping.valid() and
                requested.type == self.scene_kernels.device.type and
                (requested.index is None or requested == self.scene_kernels.device) and
                mesh.faces is self._fixed[0] and mesh.verts is self._fixed[1] and
                self.scene_kernels is mapping.kernels and
                self.coefficient_kernels is self._buffers[-2] and self.vertices is self._buffers[-1] and
                tuple(t._version for t in self._fixed) == self._fixed_versions and
                tuple(t._version for t in self._buffers) == self._versions)
