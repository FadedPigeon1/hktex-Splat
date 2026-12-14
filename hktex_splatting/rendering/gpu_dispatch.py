"""Own fixed device triangle/tile geometry for HKS scheduling.

Main API: DeviceDispatchGeometry."""
import numpy as np
import torch


class DeviceDispatchGeometry:
    """Only fixed camera layout; rebuild alongside PreparedGeometry."""
    def __init__(self, geometry):
        if geometry.dispatch_backend != 'stable' or not geometry.buffers_valid():
            raise ValueError('GPU dispatch requires valid stable camera geometry')
        self.geometry = geometry
        self._policy = (geometry.face_count, geometry.tile_size, geometry.requested_device,
                        geometry.dispatch_backend, id(geometry._layout))
        device = geometry.bary.device
        def tensor(a): return torch.tensor(np.array(a, copy=True), device=device)
        self.face_counts = tensor(geometry._face_counts)
        self.face_starts = tensor(geometry._face_starts)
        self.pixel_counts = np.bincount(geometry._foreground_faces, minlength=geometry.face_count)
        self.pixel_counts.flags.writeable = False
        self._buffers = (self.face_counts, self.face_starts)
        self._versions = tuple(t._version for t in self._buffers)

    def valid(self):
        """True while the source geometry and these device buffers are unchanged."""
        buffers = (self.face_counts, self.face_starts)
        g = self.geometry
        return (self._policy == (g.face_count, g.tile_size, g.requested_device,
                                g.dispatch_backend, id(g._layout)) and g.buffers_valid() and
                all(a is b for a, b in zip(buffers, self._buffers)) and
                tuple(t._version for t in buffers) == self._versions)
