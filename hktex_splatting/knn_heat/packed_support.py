"""Prepare triangle bounds and pack live candidates for the resident selector.

The bounds are fixed for a mesh, spectral embedding and visibility image.
Each call searches the current source embeddings, which can move during training.
This module serves the resident selector and its fallback, rather than the
per-pixel spectral KNN path in triangle_kernel_support.py.
"""

import numpy as np
import torch


class PreparedSupport:
    """Snapshot the geometry needed to find candidate kernels for visible faces.

    Each face is bounded by a sphere in spectral embedding space. Its center
    is the mean of its three corner embeddings, and its radius is the farthest
    corner from that center. Rebuild this snapshot when geometry changes.
    """

    @torch.no_grad()
    def __init__(
        self, faces, embedding, face_ids, neighbors, face_chunk=128,
        profile=False, *, execution_batch_faces=0,
    ):
        ids = np.asarray(face_ids)
        if (ids.ndim != 2 or ids.dtype.kind not in 'iu'
                or np.any(ids < -1) or np.any(ids >= len(faces))):
            raise ValueError('Invalid support visibility')
        if neighbors < 1 or face_chunk < 1 or embedding.ndim != 2:
            raise ValueError('Invalid support geometry/policy')
        if embedding.requires_grad:
            raise ValueError('Prepared support requires the fixed spectral archive')

        self.faces = faces
        self.embedding = embedding
        self.face_ids = ids.copy()
        self.versions = (faces._version, embedding._version)
        self.visible = np.unique(ids[ids >= 0])
        self.face_count = len(faces)
        self.device = embedding.device
        self.dim = embedding.shape[1]
        self.neighbors = neighbors
        self.face_chunk = face_chunk
        self.profile = profile
        self.calls = 0

        self.chunks = []
        for begin in range(0, len(self.visible), face_chunk):
            visible_faces = self.visible[begin:begin + face_chunk]
            face_indices = torch.as_tensor(visible_faces, device=self.device)
            corners = embedding[faces[face_indices].long()].double()
            center = corners.mean(dim=1)
            corner_distances = torch.linalg.vector_norm(corners - center[:, None], dim=-1)
            radius = corner_distances.amax(dim=1)
            self.chunks.append((begin, center, radius))

        # The tiled GPU selector can regroup the same bounds into larger batches.
        # The legacy Torch path continues to use the original chunks.
        if execution_batch_faces and execution_batch_faces != 512:
            raise ValueError('Audited execution batch must be 512 faces')
        self.execution_chunks = self.chunks
        if execution_batch_faces and self.chunks:
            centers = torch.cat([center for _, center, _ in self.chunks])
            radii = torch.cat([radius for _, _, radius in self.chunks])
            self.execution_chunks = [
                (begin, centers[begin:begin + execution_batch_faces],
                 radii[begin:begin + execution_batch_faces])
                for begin in range(0, len(self.visible), execution_batch_faces)
            ]

    def matches(self, faces, embedding, face_ids, neighbors, face_chunk=128):
        """Check whether the geometry and selection settings still match."""
        return (
            faces is self.faces
            and embedding is self.embedding
            and (faces._version, embedding._version) == self.versions
            and neighbors == self.neighbors
            and face_chunk == self.face_chunk
            and np.array_equal(face_ids, self.face_ids)
        )

    @torch.no_grad()
    def candidate_rows(self, sources, pool_cap=128, guard=1e-5):
        """Return one int32 row per visible face, in sorted face-ID order.

        Column zero gives the candidate count; the remaining columns hold
        ascending source IDs padded with the source count as a sentinel.
        Without a pool cap, the count can exceed the 512 stored IDs so the
        caller can report overflow. Preserve float64 distances and Torch's
        existing top-k tie behavior when applying a cap.
        """
        source_count = len(sources)
        width = min(source_count, pool_cap or 512)
        rows = torch.empty(
            (len(self.visible), width + 1), dtype=torch.int32, device=self.device,
        )
        if not self.chunks:
            return rows

        live_sources = sources.double()
        capped = bool(pool_cap and pool_cap < source_count)
        if not capped:
            source_ids = torch.arange(source_count, device=self.device)
        neighbor_rank = min(self.neighbors, source_count)

        for begin, center, radius in self.chunks:
            distances = torch.cdist(
                center, live_sources, compute_mode='donot_use_mm_for_euclid_dist',
            )
            # A distance changes by at most the face radius between its center
            # and a point on the face. Allow for that change on both sides of
            # the kth-neighbor comparison, plus the numerical guard.
            kth_distance = distances.kthvalue(neighbor_rank, dim=1).values[:, None]
            face_radius = radius[:, None]
            limit = kth_distance + 2 * face_radius + guard * (1 + kth_distance + face_radius)
            within_bounds = distances <= limit

            if capped:
                masked_distances = distances.masked_fill(~within_bounds, float('inf'))
                nearest_ids = masked_distances.topk(pool_cap, dim=1, largest=False).indices
                valid = within_bounds.gather(1, nearest_ids)
                count = valid.sum(dim=1)
                ordered_ids = torch.where(valid, nearest_ids, source_count).sort(dim=1).values
            else:
                count = within_bounds.sum(dim=1)
                padded_ids = torch.where(within_bounds, source_ids[None, :], source_count)
                if width < source_count:
                    ordered_ids = padded_ids.topk(width, dim=1, largest=False, sorted=True).values
                else:
                    ordered_ids = padded_ids.sort(dim=1).values

            chunk_rows = rows[begin:begin + len(center)]
            chunk_rows[:, 0] = count
            chunk_rows[:, 1:] = ordered_ids

        return rows
