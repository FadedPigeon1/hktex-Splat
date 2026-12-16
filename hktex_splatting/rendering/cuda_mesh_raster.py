"""Rasterize fresh CUDA views with nvdiffrast.

The two I/O paths share the camera projection parameters and triangle raster.
HKS can use Triton to fuse projection and decode top-down visibility buffers.
"""
import math
import numpy as np
import torch


def _projection_parameters(camera):
    from hktex_splatting.rendering.camera_raster import perspective_camera_basis

    origin, basis = perspective_camera_basis(camera['position'], camera['target'])
    tan_y = math.tan(math.radians(camera['fov_y_degrees']) / 2)
    tan_x = tan_y * camera['width'] / camera['height']
    return origin, basis, tan_x, tan_y


def clip_positions(vertices, camera, near):
    """Project vertices to clip coordinates using the Torch reference."""
    origin, basis, tan_x, tan_y = _projection_parameters(camera)
    relative = vertices - torch.tensor(origin, device=vertices.device, dtype=vertices.dtype)
    rotation = torch.tensor(basis, device=vertices.device, dtype=vertices.dtype)
    # Camera geometry must not inherit the trainer's TF32 GEMM policy. Keep
    # explicit float32 products/sums rather than a potentially TF32 matmul.
    xyz = ((relative[:, 0, None] * rotation[0] + relative[:, 1, None] * rotation[1])
           + relative[:, 2, None] * rotation[2])
    # Infinite far plane; explicit GPU near plane avoids catastrophic depth
    # quantization from the CPU prepass's extremely small near setting.
    return torch.stack((xyz[:, 0] / tan_x, xyz[:, 1] / tan_y, xyz[:, 2] - 2 * near, xyz[:, 2]), dim=1)


class CudaMeshRaster:
    """Own the fixed device mesh and decode fresh visibility for each view."""

    project = staticmethod(clip_positions)

    def __init__(self, vertices, faces, device='cuda', near=.01):
        if not math.isfinite(near) or near <= 0:
            raise ValueError('GPU near plane must be finite and positive')
        if not 0 < len(faces) < 2**24:
            raise ValueError('GPU raster requires nonempty float32-exact triangle IDs')
        try:
            import nvdiffrast.torch as dr
        except ImportError as exc:
            raise RuntimeError(
                'Install optional nvdiffrast with a compatible CUDA toolkit; no silent CPU fallback'
            ) from exc
        self.dr, self.near = dr, near
        self.vertices = torch.tensor(np.asarray(vertices), device=device, dtype=torch.float32)
        self.faces = torch.tensor(np.asarray(faces), device=device, dtype=torch.int32)
        self.context = dr.RasterizeCudaContext(device=self.vertices.device)
        self._versions = (self.vertices._version, self.faces._version)
        self.validation = self.validate()

    @torch.no_grad()
    def validate(self):
        """Small hardware check for row orientation, perspective, occlusion and clipping.

        Only this bounded setup diagnostic downloads raster buffers. Shared-edge
        coverage may differ from the float64 CPU raster; interior faces must agree.
        """
        from hktex_splatting.rendering.camera_raster import rasterize_visible_triangles
        camera=dict(position=[0,0,0],target=[0,0,1],width=32,height=32,fov_y_degrees=60.)
        vertices=np.array([[-.6,-.5,1.],[.6,-.5,1.6],[0,.65,1.2],
                           [-.15,-.15,.5],[.15,-.15,.5],[0,.2,.5]],dtype=np.float32)
        faces=np.array([[0,1,2],[3,4,5]],dtype=np.int32)
        device_vertices = torch.tensor(vertices, device=self.vertices.device)
        device_faces = torch.tensor(faces, device=self.vertices.device)
        clip=clip_positions(device_vertices,camera,.01)
        rast,_=self.dr.rasterize(self.context,clip[None],device_faces,resolution=[32,32],grad_db=False)
        self.validate_io(device_vertices, camera, clip, rast)
        rast=rast[0].flip(0).cpu().numpy()
        actual=rast[:,:,3].astype(np.int64)-1
        bary=np.concatenate((rast[:,:,:2],1-rast[:,:,:2].sum(-1,keepdims=True)),-1)
        _,_,_,expected,bc=rasterize_visible_triangles(vertices,faces,np.arange(2),
            camera['position'],camera['target'],32,32,60.)
        interior=(expected>=0)&(bc.min(-1)>.05)
        gpu_interior=(actual>=0)&(bary.min(-1)>.05)
        if (not interior.any() or not np.array_equal(actual[interior],expected[interior]) or
                not np.array_equal(actual[gpu_interior],expected[gpu_interior])):
            raise RuntimeError('GPU raster interior visibility disagrees with CPU reference')
        error=float(np.abs(bary[interior]-bc[interior]).max())
        if error>2e-5:raise RuntimeError(f'GPU raster perspective barycentrics disagree with CPU reference; max_abs={error:.9g}, tolerance=2e-5')
        behind=torch.tensor(vertices[:3]*.005,device=clip.device)
        clipped,_=self.dr.rasterize(self.context,clip_positions(behind,camera,.01)[None],
            torch.tensor([[0,1,2]],device=clip.device,dtype=torch.int32),resolution=[32,32],grad_db=False)
        if bool((clipped[:,:,:,3]!=0).any()):raise RuntimeError('GPU raster near-plane clipping failed')
        return dict(passed=True,interior_samples=int(interior.sum()),bary_max_abs=error,
            scope='32-square synthetic GPU setup check; raster edges are not bit-exact CPU coverage')

    def validate_io(self, vertices, camera, clip, raster):
        """Reference I/O is checked by the visibility and barycentric checks."""

    @staticmethod
    def decode(rast, height, width, *, include_depth=True):
        """Top-down face IDs (-1 empty), barycentrics and optional depth from an nvdiffrast raster."""
        # nvdiffrast stores bottom-up image rows; existing camera images are top-down.
        rast = rast[0].flip(0)
        ids = rast[:, :, 3].long() - 1
        uv = rast[:, :, :2]
        bary = torch.cat((uv, 1 - uv.sum(-1, keepdim=True)), dim=-1)
        bary = torch.where((ids >= 0)[:, :, None], bary, 0.)
        return ids, bary, rast[:, :, 2] if include_depth else None

    @torch.no_grad()
    def buffers(self, camera, *, include_depth=True):
        """Return top-down face IDs, barycentrics, and optional raster depth."""
        if self._versions != (self.vertices._version, self.faces._version):
            raise ValueError('Fixed raster geometry changed')
        height, width = camera['height'], camera['width']
        clip = self.project(self.vertices, camera, self.near)
        raster = self.rasterize(clip, height, width)
        return self.decode(raster, height, width, include_depth=include_depth)

    def rasterize(self, clip, height, width):
        """Rasterize clip-space vertices with nvdiffrast; return the raw [1, H, W, 4] buffer."""
        raster, _ = self.dr.rasterize(self.context, clip[None].contiguous(), self.faces,
                                      resolution=[height, width], grad_db=False)
        return raster


class HksCudaMeshRaster(CudaMeshRaster):
    """Run the same coverage/depth rasterizer with fused device input/output."""

    @staticmethod
    def project(vertices, camera, near):
        """Triton version of clip_positions."""
        import triton
        from hktex_splatting.triton.raster_kernels import project_vertices

        origin, basis, tan_x, tan_y = _projection_parameters(camera)
        # Pass scalar camera parameters as kernel arguments. This avoids host
        # tensor uploads and makes changed cameras use the same compiled kernel.
        scalars = (*origin, *basis.flat, 1.0 / tan_x, 1.0 / tan_y, 2 * near)
        clip = torch.empty((len(vertices), 4), device=vertices.device, dtype=vertices.dtype)
        project_vertices[(triton.cdiv(len(vertices), 256),)](
            vertices, clip, len(vertices), *map(float, scalars), 256,
            enable_fp_fusion=False)
        return clip

    @staticmethod
    def decode(raster, height, width, *, include_depth=True):
        """Triton version of CudaMeshRaster.decode."""
        import triton
        from hktex_splatting.triton.raster_kernels import decode_pixels

        ids = torch.empty((height, width), device=raster.device, dtype=torch.int64)
        bary = torch.empty((height, width, 3), device=raster.device, dtype=raster.dtype)
        depth = bary.new_empty((height, width)) if include_depth else None
        decode_pixels[(triton.cdiv(height * width, 256),)](
            raster, ids, bary, depth, height, width, 256, STORE_DEPTH=include_depth)
        return ids, bary, depth

    def validate_io(self, vertices, camera, clip, raster):
        """Require the fused projection and decode to match the Torch reference exactly."""
        torch.testing.assert_close(self.project(vertices, camera, .01), clip, atol=0, rtol=0)
        shape = camera['height'], camera['width']
        reference = super().decode(raster, *shape)
        torch.testing.assert_close(self.decode(raster, *shape), reference, atol=0, rtol=0)
        torch.testing.assert_close(self.decode(raster, *shape, include_depth=False),
                                   (*reference[:2], None), atol=0, rtol=0)
