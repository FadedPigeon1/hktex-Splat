"""Build camera transforms and rasterize mesh visibility for CPU references.

The NumPy and Numba paths clip triangles to the camera frustum and return the
winning original face, depth, and perspective-correct barycentrics at each
pixel. CUDA projection also uses the camera basis defined here.
"""
import math
import numpy as np


def perspective_camera_basis(camera_position, camera_look_at):
    """Return camera origin and a world-to-camera basis with positive forward Z."""
    origin = np.asarray(camera_position, dtype=np.float64)
    forward = np.asarray(camera_look_at, dtype=np.float64) - origin
    forward /= np.linalg.norm(forward)
    up_hint = np.array([0.0, 1.0, 0.0])
    if abs(forward @ up_hint) > 0.99:
        up_hint = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, up_hint)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return origin, np.stack((right, up, forward), axis=1)


def clip_camera_polygon(polygon, plane_normal, plane_offset=0.0):
    """Clip camera XYZ and optional attributes, interpolating entire vertex rows."""
    clipped = []
    if not len(polygon):
        return np.empty((0, polygon.shape[1]), dtype=np.float64)
    previous = polygon[-1]
    previous_distance = previous[:3] @ plane_normal - plane_offset
    for current in polygon:
        distance = current[:3] @ plane_normal - plane_offset
        if (distance >= 0.0) != (previous_distance >= 0.0):
            fraction = previous_distance / (previous_distance - distance)
            clipped.append(previous + fraction * (current - previous))
        if distance >= 0.0:
            clipped.append(current)
        previous, previous_distance = current, distance
    return np.asarray(clipped, dtype=np.float64).reshape(-1, polygon.shape[1])


def _frustum(vertices, width, height, fov_y):
    """Return perspective scales and the near, left, right, bottom and top planes."""
    tan_y = math.tan(math.radians(fov_y) / 2.0)
    tan_x = tan_y * width / height
    # Keep the mesh scale calculation in the input dtype, before float64 casting.
    scale = max(float(np.linalg.norm(np.ptp(vertices, axis=0))), 1e-12)
    near = max(scale * 1e-7, 1e-12)
    normals = np.array([[0., 0., 1.], [1., 0., tan_x], [-1., 0., tan_x],
                        [0., 1., tan_y], [0., -1., tan_y]])
    offsets = np.array([near, 0., 0., 0., 0.])
    return tan_x, tan_y, normals, offsets


def rasterize_visible_triangles(vertices, faces, visible_face_ids, camera_position,
                                camera_look_at, image_width, image_height, fov_y):
    """Fill projected interiors at pixel centers using barycentrics and a Z buffer.

    Only the already-selected visible faces participate. Depth is interpolated
    perspectively (reciprocal Z), not linearly in screen space. Return RGB image,
    depth buffer, count of original faces covering at least one pixel, winning
    original mesh face IDs, and perspective-correct original-face barycentrics.
    """
    origin, basis = perspective_camera_basis(camera_position, camera_look_at)
    tan_x, tan_y, normals, offsets = _frustum(vertices, image_width, image_height, fov_y)
    depth_buffer = np.full((image_height, image_width), np.inf)
    face_buffer = np.full((image_height, image_width), -1, dtype=np.int64)
    barycentric_buffer = np.full((image_height, image_width, 3), np.nan)
    rasterized_count = 0
    corner_barycentrics = np.eye(3)
    for face_id in visible_face_ids:
        camera_vertices = (vertices[faces[face_id]].astype(np.float64) - origin) @ basis
        polygon = np.column_stack((camera_vertices, corner_barycentrics))
        for normal, offset in zip(normals, offsets):
            polygon = clip_camera_polygon(polygon, normal, offset)
            if len(polygon) < 3:
                break
        if len(polygon) < 3:
            continue
        face_covers_pixels = False
        # Clipping can turn a triangle into a polygon; fill a triangle fan.
        for index in range(1, len(polygon) - 1):
            triangle = polygon[[0, index, index + 1]]
            z = triangle[:, 2]
            screen = np.column_stack((
                (triangle[:, 0] / (z * tan_x) + 1.0) * image_width / 2.0,
                (1.0 - triangle[:, 1] / (z * tan_y)) * image_height / 2.0,
            ))
            lower = np.maximum(np.ceil(screen.min(axis=0) - 0.5), [0, 0]).astype(int)
            upper = np.minimum(np.floor(screen.max(axis=0) - 0.5),
                               [image_width - 1, image_height - 1]).astype(int)
            if np.any(lower > upper):
                continue
            a, b, c = screen
            denominator = ((b[1] - c[1]) * (a[0] - c[0])
                           + (c[0] - b[0]) * (a[1] - c[1]))
            if abs(denominator) <= 1e-12:
                continue
            x, y = np.meshgrid(np.arange(lower[0], upper[0] + 1) + 0.5,
                               np.arange(lower[1], upper[1] + 1) + 0.5)
            w0 = ((b[1] - c[1]) * (x - c[0]) + (c[0] - b[0]) * (y - c[1])) / denominator
            w1 = ((c[1] - a[1]) * (x - c[0]) + (a[0] - c[0]) * (y - c[1])) / denominator
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-10) & (w1 >= -1e-10) & (w2 >= -1e-10)
            face_covers_pixels |= bool(inside.any())
            reciprocal_z = w0 / z[0] + w1 / z[1] + w2 / z[2]
            depth = np.full_like(reciprocal_z, np.inf)
            np.divide(1.0, reciprocal_z, out=depth, where=inside & (reciprocal_z > 0.0))
            region = depth_buffer[lower[1]:upper[1] + 1, lower[0]:upper[0] + 1]
            wins = inside & (depth < region)
            region[wins] = depth[wins]
            face_region = face_buffer[lower[1]:upper[1] + 1, lower[0]:upper[0] + 1]
            bary_region = barycentric_buffer[lower[1]:upper[1] + 1, lower[0]:upper[0] + 1]
            face_region[wins] = face_id
            if wins.any():
                # Clipped vertex attributes express barycentrics in the original
                # face. Perspective-correct interpolation preserves that mapping.
                perspective_weights = np.column_stack((
                    w0[wins] / z[0], w1[wins] / z[1], w2[wins] / z[2],
                )) / reciprocal_z[wins, None]
                bary_region[wins] = perspective_weights @ triangle[:, 3:]
        rasterized_count += int(face_covers_pixels)
    image = np.zeros((image_height, image_width, 3), dtype=np.uint8)
    image[np.isfinite(depth_buffer)] = [0, 255, 0]
    return image, depth_buffer, rasterized_count, face_buffer, barycentric_buffer


def _kernel_args(vertices, faces, face_ids, camera_position, camera_look_at,
                 image_width, image_height, fov_y):
    """Prepare the same camera/frustum as the original, without altering face order."""
    tan_x, tan_y, normals, offsets = _frustum(vertices, image_width, image_height, fov_y)
    vertices = np.ascontiguousarray(vertices, dtype=np.float64)
    faces = np.ascontiguousarray(faces, dtype=np.int64)
    face_ids = np.ascontiguousarray(face_ids, dtype=np.int64)
    origin, basis = perspective_camera_basis(camera_position, camera_look_at)
    return (vertices, faces, face_ids, origin, basis, image_width, image_height,
            tan_x, tan_y, normals, offsets)


def rasterize_numba(vertices, faces, visible_face_ids, camera_position,
                    camera_look_at, image_width, image_height, fov_y):
    """Same rules as rasterize_visible_triangles, compiled with Numba."""
    from hktex_splatting.rendering.fast_raster import _fast_kernel

    return _fast_kernel(*_kernel_args(
        vertices, faces, visible_face_ids, camera_position, camera_look_at,
        image_width, image_height, fov_y))

