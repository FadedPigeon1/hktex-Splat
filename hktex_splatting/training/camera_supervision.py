"""Build camera-space targets for HKTex and HKS training and evaluation.

CameraSupervision rasterizes the fixed mesh, samples target RGB at visible
pixels and optionally applies lighting. With lit image views (LitViews) and
lighting mode 'precomputed', each batch also carries data['shading'], the
per-pixel shading multiplier gathered exactly like data['colour']. validation_subset preserves pixel
locations when a correctness check uses only part of a frame.
"""
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch


def _numpy(value):
    """NumPy array of a tensor (detached, on CPU) or of an array-like."""
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


class CameraSupervision(torch.utils.data.IterableDataset):
    """Rasterize a fresh CUDA view per step and yield its visible points with target colors."""

    def __init__(self, original, resolution, views=('top','side','three_quarter','logo_closeup'),
                 *, target_sampler=None, max_texture_bytes=512*1024**2,
                 raster_near=.01, lighting=None, camera_path=None,
                 fused_raster_io=False, image_views=None):
        super().__init__()
        from hktex_splatting.rendering.cameras import cameras
        self.original, self.cfg, self.tex_img = original, original.cfg, original.tex_img
        self.mesh = original.mesh

        # Held-out cameras share the training sampler's fixed texture data.
        self.target_sampler = target_sampler
        if target_sampler is None:
            from hktex_splatting.training.target_texture import TargetTexture
            target_mesh = self.mesh.copy()
            target_mesh.original_uv = _numpy(original.uv).copy()
            target_mesh.original_faces = _numpy(original.tex_faces).copy()
            self.target_sampler = TargetTexture(target_mesh, device='cuda', max_bytes=max_texture_bytes)

        self.lighting = dict(lighting or {'mode': 'none'})
        self._lighting_normals = {}
        # Precomputed shading arrives per pixel with the image targets; no normals needed.
        if self.lighting['mode'] not in ('none', 'precomputed'):
            corners = np.asarray(self.mesh.vertices)[np.asarray(self.mesh.faces)]
            normals = np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0])
            self._face_normals = (normals/np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)).astype(np.float32)
        from hktex_splatting.rendering.cuda_mesh_raster import CudaMeshRaster, HksCudaMeshRaster
        raster_class = HksCudaMeshRaster if fused_raster_io else CudaMeshRaster
        self.raster = raster_class(self.mesh.vertices, self.mesh.faces, near=raster_near)
        self.device_vertices = self.raster.vertices
        self.device_faces = self.raster.faces.long()
        # Image mode: cameras and target pixels come from an ImageViews set, not the texture.
        self.image_views = image_views
        if image_views is not None:
            lit = hasattr(image_views, 'shading')
            if lit and self.lighting['mode'] != 'precomputed':
                raise ValueError('Lit image targets with shading require --lighting precomputed')
            if not lit and self.lighting['mode'] != 'none':
                raise ValueError('Image targets already contain their lighting; use --lighting none')
            if image_views.resolution != resolution:
                raise ValueError('Image targets were loaded at a different resolution')
            self.cameras = dict(image_views.cameras)
            self.views = tuple(image_views.names)
        else:
            if self.lighting['mode'] == 'precomputed':
                raise ValueError('Precomputed lighting requires lit image targets with per-pixel shading')
            self.cameras = cameras(path=camera_path, resolution=resolution)
            self.views = views
        self._fixed_vertices = np.asarray(self.mesh.vertices).copy()
        self._fixed_faces = np.asarray(self.mesh.faces).copy()
        self._mesh_check_worker = ThreadPoolExecutor(max_workers=1) if fused_raster_io else None
        self.raster_calls = self.frames = 0
        self.raster_seconds = self.target_seconds = 0.

    def _check_fixed_mesh(self):
        vertices, faces = self.mesh.vertices, self.mesh.faces
        if self._mesh_check_worker is None:
            valid = np.array_equal(vertices, self._fixed_vertices) and np.array_equal(faces, self._fixed_faces)
        else:
            # Both NumPy comparisons run on read-only inputs. The worker only
            # reads the CPU mesh and never interacts with CUDA.
            vertex_check = self._mesh_check_worker.submit(np.array_equal, vertices, self._fixed_vertices)
            valid_faces = np.array_equal(faces, self._fixed_faces)
            valid = vertex_check.result() and valid_faces
        if not valid:
            raise ValueError('Fixed raster mesh changed; rebuild the camera dataset')

    def visibility_buffers(self, name):
        """Rasterize one fresh view; return its device face IDs and barycentrics."""
        if self._mesh_check_worker is None:
            self._check_fixed_mesh()
        start = time.perf_counter()
        ids, bary, _ = self.raster.buffers(self.cameras[name], include_depth=False)
        raster_elapsed = time.perf_counter() - start
        if self._mesh_check_worker is not None:
            # CUDA reads its own fixed snapshot. Check the CPU source before
            # publishing the frame, while device work can proceed.
            self._check_fixed_mesh()
        self.raster_seconds += raster_elapsed
        self.raster_calls += 1
        return ids, bary

    @torch.no_grad()
    def shade_target(self, batch, name):
        """Prepare fixed face normals/current view directions and shared lit targets."""
        if self.lighting['mode'] in ('none', 'precomputed'):
            if self.lighting.get('view_dependence'):
                # Camera position minus surface point (normalised mesh space), as for lit modes.
                colour = batch['colour']
                batch['lighting_view'] = colour.new_tensor(self.cameras[name]['position'])-batch['pos'].to(colour)
            return batch
        start = time.perf_counter()
        from hktex_splatting.rendering.reference_mesh import shade_batch
        colour = batch['colour']
        key = (colour.device, colour.dtype)
        if key not in self._lighting_normals:
            self._lighting_normals[key] = torch.as_tensor(self._face_normals, device=colour.device, dtype=colour.dtype)
        batch['lighting_normal'] = self._lighting_normals[key][batch['face_id'].to(colour.device).long()]
        batch['lighting_view'] = colour.new_tensor(self.cameras[name]['position'])-batch['pos'].to(colour)
        batch['colour'] = shade_batch(colour, batch, self.lighting)
        self.target_seconds += time.perf_counter()-start
        return batch

    def __iter__(self):
        index = 0
        while True:
            name = self.views[index % len(self.views)]
            index += 1
            ids, bary = self.visibility_buffers(name)
            start = time.perf_counter()
            if self.image_views is not None:
                # Train only where the image itself is opaque. Dropped pixels
                # get id -1 so the HKS surface and the batch stay consistent.
                rgb_all, mask_all = self.image_views.device_tensors(ids.device)
                view_index = self.image_views.index[name]
                ids = torch.where(mask_all[view_index], ids, -1)
            flat_ids = ids.flatten()
            pixels = torch.where(flat_ids >= 0)[0]
            if not len(pixels):
                raise ValueError('Camera frame has no visible mesh pixels')
            fi = flat_ids[pixels]
            bc = bary.reshape(-1, 3)[pixels]
            if self.image_views is not None:
                colour = rgb_all[view_index].reshape(-1, 3)[pixels]
            else:
                colour = self.target_sampler.sample_device(fi, bc)
            pos = (self.device_vertices[self.device_faces[fi]] * bc[:, :, None]).sum(1)
            self.target_seconds += time.perf_counter() - start
            # _camera_device is part of the hashed evaluation identity; keep it comparable with older runs.
            batch = dict(pos=pos, face_id=fi, bary=bc, colour=colour,
                _camera_ids=ids, _camera_bary=bary, _camera_pixels=pixels, _camera_device=True,
                _camera_frame=dict(view=name, index=index, camera=self.cameras[name].copy()))
            if self.lighting['mode'] == 'precomputed':
                # Same pixel gather as the target colour, so rows stay aligned.
                if self.lighting.get('learn'):
                    # Learned lighting: shade_batch forms basis @ current coefficients.
                    basis = self.image_views.device_basis(ids.device)
                    batch['shading_basis'] = basis[view_index].reshape(-1, basis.shape[-1])[pixels]
                    batch['preset_index'] = torch.full((len(pixels),), int(self.image_views.preset_index[view_index]),
                                                       dtype=torch.long, device=ids.device)
                    if self.image_views.light_visibility is not None:
                        # Learned light geometry: surface samples + current shadow bits per row.
                        geometry, camera = self.image_views.light_geometry, int(self.image_views.camera_index[view_index])
                        visibility = self.image_views.light_visibility
                        batch['surface_position'] = geometry['position'][camera].reshape(-1, 3)[pixels]
                        batch['surface_normal'] = geometry['normal'][camera].reshape(-1, 3)[pixels]
                        batch['light_visibility'] = visibility[view_index].reshape(len(flat_ids), visibility.shape[-1])[pixels]  # explicit rows: zero-light presets
                        if 'view' in geometry:  # principled material: per-pixel direction towards the camera
                            batch['surface_view'] = geometry['view'][camera].reshape(-1, 3)[pixels]
                        if geometry.get('sub') is not None:  # sub-pixel rays [V, R*R, S, ...], flat per-row keys
                            for key, value in geometry['sub'].items():
                                batch['surface_sub_'+key] = value[camera][pixels]
                        if 'material_raw' in geometry:  # injected per-pixel material (raw channels, e.g. GT AOVs)
                            raw = geometry['material_raw']
                            batch['material_raw_injected'] = raw[camera].reshape(-1, raw.shape[-1])[pixels]
                else:
                    batch['shading'] = self.image_views.device_shading(ids.device)[view_index].reshape(-1, 3)[pixels]
            self.frames += 1
            yield self.shade_target(batch, name)


def validation_subset(data, samples):
    """Keep the first visible pixels in their true screen positions for gates."""
    result = {key:value[:samples] for key,value in data.items() if not key.startswith('_camera_')}
    ids=data['_camera_ids'].clone()
    foreground=torch.where(ids.flatten()>=0)[0]
    ids.view(-1)[foreground[samples:]]=-1
    result.update(_camera_ids=ids,_camera_bary=data['_camera_bary'].clone())
    return result
