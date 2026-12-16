"""Fuse the projection and buffer decoding around HKS CUDA rasterization."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["count", "ox", "oy", "oz", "r00", "r01", "r02",
                              "r10", "r11", "r12", "r20", "r21", "r22",
                              "inv_x", "inv_y", "twice_near"])
def project_vertices(vertices, clip, count, ox, oy, oz, r00, r01, r02,
                     r10, r11, r12, r20, r21, r22, inv_x, inv_y, twice_near,
                     block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    valid = i < count
    x = tl.load(vertices + 3 * i, valid, 0) - ox
    y = tl.load(vertices + 3 * i + 1, valid, 0) - oy
    z = tl.load(vertices + 3 * i + 2, valid, 0) - oz
    # Match the reference operation order, including rounded scalar reciprocals.
    camera_x = (x * r00 + y * r10) + z * r20
    camera_y = (x * r01 + y * r11) + z * r21
    camera_z = (x * r02 + y * r12) + z * r22
    tl.store(clip + 4 * i, camera_x * inv_x, valid)
    tl.store(clip + 4 * i + 1, camera_y * inv_y, valid)
    tl.store(clip + 4 * i + 2, camera_z - twice_near, valid)
    tl.store(clip + 4 * i + 3, camera_z, valid)


@triton.jit(do_not_specialize=["height", "width"])
def decode_pixels(raster, ids, bary, depth, height, width, block: tl.constexpr,
                  STORE_DEPTH: tl.constexpr = True):
    i = tl.program_id(0) * block + tl.arange(0, block)
    valid = i < height * width
    source = ((height - 1 - i // width) * width + i % width) * 4
    face = tl.load(raster + source + 3, valid, 0).to(tl.int64) - 1
    u = tl.load(raster + source, valid, 0)
    v = tl.load(raster + source + 1, valid, 0)
    foreground = face >= 0
    tl.store(ids + i, face, valid)
    tl.store(bary + 3 * i, tl.where(foreground, u, 0.0), valid)
    tl.store(bary + 3 * i + 1, tl.where(foreground, v, 0.0), valid)
    tl.store(bary + 3 * i + 2, tl.where(foreground, 1.0 - (u + v), 0.0), valid)
    if STORE_DEPTH:
        z = tl.load(raster + source + 2, valid, 0)
        tl.store(depth + i, z, valid)
