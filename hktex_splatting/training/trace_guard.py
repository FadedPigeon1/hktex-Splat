"""Keep kernels whose geodesic move failed at their previous position.

The original GPU tracer (hktex.modules.tracer.GPUGeodesicTracer) walks each kernel
along a straightest geodesic with digeo. Its default step bound is unlimited, and on
reconstructed meshes with sliver triangles a walk can cycle forever; a finite
trainer.tracer.max_iterations stops it, but the stopped walk may hand back a
non-finite position. The tracer already restores walks that return face -1; this
guard extends the same rule to non-finite coordinates, out-of-range faces and
non-finite transported momentum, without editing the original tracer.

The guard runs on the device without host synchronization and only changes rows
that would otherwise be invalid, so a run without failed walks is unchanged. It is
installed only when the tracer step bound is finite.
"""
import torch


class TraceGuard:
    """Wrap tracer.trace in place and restore invalid walks to their starting rows."""
    def __init__(self, tracer, face_count):
        self.tracer, self.face_count = tracer, int(face_count)
        self.restored = None     # device counter, read once at the end
        self._trace = tracer.trace
        tracer.trace = self.trace

    def trace(self, coords, face_ids, tangent_vector, *, transport_vector=None, out_coords=None,
              out_face_ids=None, out_transport_vector=None, **kwargs):
        """Run the original trace, then restore rows whose result is invalid."""
        # Snapshot first: trace_ passes the parameters themselves as the outputs.
        old_coords, old_faces = coords.detach().clone(), face_ids.detach().clone()
        old_transport = None if transport_vector is None else transport_vector.detach().clone()
        result = self._trace(coords, face_ids, tangent_vector, transport_vector=transport_vector,
                             out_coords=out_coords, out_face_ids=out_face_ids,
                             out_transport_vector=out_transport_vector, **kwargs)
        new_coords, new_faces = result[0], result[1]
        bad = ~torch.isfinite(new_coords).all(1) | (new_faces < 0) | (new_faces >= self.face_count)
        if len(result) > 2:
            bad |= ~torch.isfinite(result[2]).all(1)
            result[2].copy_(torch.where(bad[:, None], old_transport.to(result[2]), result[2]))
        new_coords.copy_(torch.where(bad[:, None], old_coords.to(new_coords), new_coords))
        new_faces.copy_(torch.where(bad, old_faces.to(new_faces), new_faces))
        count = bad.sum()
        self.restored = count if self.restored is None else self.restored + count
        return result

    def summary(self):
        """Number of restored kernel moves (synchronizes once)."""
        return dict(restored_kernel_moves=int(self.restored) if self.restored is not None else 0)


def install(trainer):
    """Guard trainer.tracer when its step bound is finite; return the guard or None."""
    bound = getattr(trainer.tracer.cfg, 'max_iterations', None)
    if bound is None or bound >= 2**62:
        return None
    return TraceGuard(trainer.tracer, trainer.mesh.faces.shape[0])
