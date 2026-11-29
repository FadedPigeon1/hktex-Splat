"""Cull fixed mesh faces before passing them to the CPU rasterizer."""

import numpy as np

from hktex_splatting.rendering.fast_raster import StaticRaster, _fast_kernel


class BVHRaster(StaticRaster):
    """Use a fixed bounding volume hierarchy to reject faces outside the view."""

    def __init__(self, vertices, faces, leaf_size=64):
        super().__init__(vertices, faces)
        triangles = self.vertices[self.faces]
        face_low, face_high = triangles.min(axis=1), triangles.max(axis=1)
        del triangles
        centers = (face_low + face_high) * .5
        self.nodes = []

        def build(face_ids):
            low = face_low[face_ids].min(axis=0)
            high = face_high[face_ids].max(axis=0)
            node = len(self.nodes)
            self.nodes.append(None)
            left = right = -1
            if len(face_ids) > leaf_size:
                node_centers = centers[face_ids]
                axis = int(np.ptp(node_centers, axis=0).argmax())
                order = np.argsort(node_centers[:, axis], kind='stable')
                middle = len(face_ids) // 2
                left = build(face_ids[order[:middle]])
                right = build(face_ids[order[middle:]])
            self.nodes[node] = (low, high, face_ids, left, right)
            return node

        if len(self.faces):
            build(self.face_ids)
        self.last_counts = {}

    def all_buffers(self, camera):
        params = self._camera_parameters(camera)
        origin, basis, _, _, _, _, normals, offsets = params
        world_normals = normals @ basis.T
        positive = np.maximum(world_normals, 0)
        negative = np.minimum(world_normals, 0)
        pending = [0] if self.nodes else []
        selected = []
        visited = 0
        while pending:
            low, high, face_ids, left, right = self.nodes[pending.pop()]
            visited += 1
            relative_low = low - origin
            relative_high = high - origin
            # Pad the bounds against float64 rounding at the frustum edges.
            upper = positive @ relative_high + negative @ relative_low - offsets
            tolerance = 1e-11 * (1 + np.linalg.norm(relative_high) + np.linalg.norm(relative_low))
            if (upper < -tolerance).any():
                continue
            lower = positive @ relative_low + negative @ relative_high - offsets
            if left < 0 or (lower > tolerance).all():
                selected.append(face_ids)
            else:
                pending.extend((right, left))
        # Keep original face order so equal-depth pixels have the same winner.
        visible_faces = np.sort(np.concatenate(selected)) if selected else np.empty(0, dtype=np.int64)
        self.last_counts = dict(raster_bvh_nodes_visited=visited,
                                raster_faces_dispatched=len(visible_faces), mesh_faces=len(self.faces))
        return _fast_kernel(self.vertices, self.faces, visible_faces, *params)
