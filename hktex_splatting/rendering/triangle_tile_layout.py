"""Group visible pixels by triangle and screen tile for fixed HKS geometry.

PreparedGeometry uses build_triangle_tile_layout to prepare face-major patches
for the renderer and its benchmark reference.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class TriangleTileLayout:
    """Store pixel spans for each visible triangle/tile patch."""

    pixels: np.ndarray
    patch_offsets: np.ndarray
    patch_faces: np.ndarray
    patch_tiles: np.ndarray
    shape: tuple
    tile_size: int


def build_triangle_tile_layout(face_ids, face_count, tile_size=8):
    """Group flat pixel indices by face, then tile, preserving order within a patch."""
    ids = np.asarray(face_ids)
    if ids.ndim != 2 or tile_size not in (1, 2, 4, 8, 16):
        raise ValueError('Invalid geometry/tile size')
    if ids.dtype.kind not in 'iu' or np.any(ids >= face_count) or np.any(ids < -1):
        raise ValueError('Face ID outside mesh')

    height, width = ids.shape
    tiles_x = (width + tile_size - 1) // tile_size
    tiles_y = (height + tile_size - 1) // tile_size
    tile_count = tiles_x * tiles_y

    flat_ids = ids.ravel()
    pixels = np.flatnonzero(flat_ids >= 0)
    faces = flat_ids[pixels]
    tiles = (pixels // width // tile_size) * tiles_x + pixels % width // tile_size
    keys = faces * tile_count + tiles
    permutation = np.argsort(keys, kind='stable')
    keys = keys[permutation]
    pixels = pixels[permutation].astype(np.int32)

    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]]) if len(keys) else np.empty(0, np.int64)
    patch_keys = keys[starts]
    patch_offsets = np.r_[starts, len(keys)].astype(np.int64)
    patch_faces = (patch_keys // tile_count).astype(np.int32)
    patch_tiles = (patch_keys % tile_count).astype(np.int32)
    return TriangleTileLayout(pixels, patch_offsets, patch_faces, patch_tiles, ids.shape, tile_size)
