"""Build camera-space targets for HKTex and HKS training and evaluation.

CameraSupervision rasterizes the fixed mesh, samples target RGB at visible
pixels and optionally applies lighting. With lit image views (LitViews) and
lighting mode 'precomputed', each batch also carries data['shading'], the
per-pixel shading multiplier gathered exactly like data['colour']. validation_subset preserves pixel
locations when a correctness check uses only part of a frame.
"""
import time
import json
import hashlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch


def cpu_array(value):
    """NumPy array of a tensor (detached, on CPU) or of an array-like."""
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


class CameraSupervision(torch.utils.data.IterableDataset):
    """Cycle through camera views and yield visible points with their target colors."""

    def __init__(self, original, resolution, views=('top','side','three_quarter','logo_closeup'),
                 *, target_backend='cpu', target_sampler=None, max_texture_bytes=512*1024**2,
                 visibility='fresh', visibility_cache_bytes=64*1024**2,
                 raster_backend='cpu', raster_near=.01, lighting=None, camera_path=None,
                 fused_raster_io=False, image_views=None):
        super().__init__()
        from hktex_splatting.rendering.cameras import cameras
        self.original, self.cfg, self.tex_img = original, original.cfg, original.tex_img
        self.mesh = original.mesh

        if target_backend not in ('cpu', 'gpu'):
            raise ValueError('Unknown target sampling backend')
        self.target_backend = target_backend
        self.target_sampler = target_sampler
        self.target_mesh = None
        # Held-out GPU cameras share the training sampler's fixed texture data.
        if target_backend == 'cpu' or target_sampler is None:
            self.target_mesh = self.mesh.copy()
            self.target_mesh.original_uv = cpu_array(original.uv).copy()
            self.target_mesh.original_faces = cpu_array(original.tex_faces).copy()
        if target_backend == 'gpu' and target_sampler is None:
            from hktex_splatting.training.target_texture import TargetTexture
            self.target_sampler = TargetTexture(self.target_mesh, device='cuda', max_bytes=max_texture_bytes)

        self.lighting = dict(lighting or {'mode': 'none'})
        self._lighting_normals = {}
        # Precomputed shading arrives per pixel with the image targets; no normals needed.
        if self.lighting['mode'] not in ('none', 'precomputed'):
            corners = np.asarray(self.mesh.vertices)[np.asarray(self.mesh.faces)]
            normals = np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0])
            self._face_normals = (normals/np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)).astype(np.float32)
        self.raster_backend, self.raster_near = raster_backend, raster_near
        if raster_backend == 'nvdiffrast':
            if visibility != 'fresh' or target_backend != 'gpu':
                raise ValueError('GPU raster requires fresh visibility and GPU targets')
            from hktex_splatting.rendering.cuda_mesh_raster import CudaMeshRaster, HksCudaMeshRaster
            raster_class = HksCudaMeshRaster if fused_raster_io else CudaMeshRaster
            self.raster = raster_class(self.mesh.vertices, self.mesh.faces, near=raster_near)
            self.device_vertices = self.raster.vertices
            self.device_faces = self.raster.faces.long()
        elif raster_backend == 'cpu':
            from hktex_splatting.rendering.mesh_visibility_raster import BVHRaster

            self.raster = BVHRaster(np.asarray(self.mesh.vertices), np.asarray(self.mesh.faces))
        else:
            raise ValueError('Unknown camera raster backend')
        # Image mode: cameras and target pixels come from an ImageViews set, not the texture.
        self.image_views = image_views
        if image_views is not None:
            if raster_backend != 'nvdiffrast' or target_backend != 'gpu':
                raise ValueError('Image targets require the nvdiffrast raster and GPU targets')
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
        if visibility not in ('fresh','reuse') or visibility_cache_bytes < 1:
            raise ValueError('Invalid visibility policy/budget')
        self.visibility, self.visibility_cache_bytes = visibility, visibility_cache_bytes
        self._visibility = OrderedDict()
        self._fixed_vertices = np.asarray(self.mesh.vertices).copy()
        self._fixed_faces = np.asarray(self.mesh.faces).copy()
        self._mesh_check_worker = ThreadPoolExecutor(max_workers=1) if (
            raster_backend == 'nvdiffrast' and fused_raster_io) else None
        self.raster_calls = self.visibility_hits = self.visibility_invalidations = 0
        self.visibility_bytes = 0
        self.frames = 0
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
        """Rasterize fresh frames, or explicitly reuse immutable CPU view buffers."""
        if self._mesh_check_worker is None:
            self._check_fixed_mesh()
        signature = json.dumps(self.cameras[name],sort_keys=True,allow_nan=False)
        existing = self._visibility.get(name)
        if self.visibility == 'reuse' and existing is not None:
            if existing[0] == signature:
                if existing[1].flags.writeable or existing[2].flags.writeable:
                    raise ValueError('Retained visibility became writable; rebuild the dataset')
                self.visibility_hits += 1; self._visibility.move_to_end(name)
                return existing[1],existing[2],existing[3]
            old = self._visibility.pop(name)
            self.visibility_bytes -= old[1].nbytes+old[2].nbytes
            self.visibility_invalidations += 1
        start = time.perf_counter()
        if self.raster_backend == 'nvdiffrast':
            ids, bary, _ = self.raster.buffers(self.cameras[name], include_depth=False)
        else:_, _, _, ids, bary = self.raster.all_buffers(self.cameras[name])
        raster_elapsed = time.perf_counter() - start
        if self._mesh_check_worker is not None:
            # CUDA reads its own fixed snapshot. Check the CPU source before
            # publishing the frame, while device work can proceed.
            self._check_fixed_mesh()
        self.raster_seconds += raster_elapsed
        self.raster_calls += 1
        key = None
        if self.visibility == 'reuse':
            size = ids.nbytes+bary.nbytes
            if size > self.visibility_cache_bytes:
                raise MemoryError('One visibility frame exceeds reuse budget; use fresh or increase budget')
            while self._visibility and (len(self._visibility) >= 4 or self.visibility_bytes+size > self.visibility_cache_bytes):
                _,old = self._visibility.popitem(last=False)
                self.visibility_bytes -= old[1].nbytes+old[2].nbytes
            ids, bary = ids.copy(),bary.copy()
            ids.flags.writeable = bary.flags.writeable = False
            key = name+':'+hashlib.sha256(signature.encode()).hexdigest()
            self._visibility[name] = (signature,ids,bary,key)
            self.visibility_bytes += size
        return ids,bary,key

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
        if self.target_backend == 'cpu':
            from hktex_splatting.rendering.reference_mesh import texture_sample

        index = 0
        while True:
            name = self.views[index % len(self.views)]
            index += 1
            ids, bary, key = self.visibility_buffers(name)
            start = time.perf_counter()
            if self.raster_backend == 'nvdiffrast':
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
            else:
                mask = ids >= 0
                if not mask.any():
                    raise ValueError('Camera frame has no visible mesh pixels')
                fi = ids[mask].astype(np.int64)
                visible_bary = bary[mask]
                bc = visible_bary.astype(np.float32)
                if self.target_backend == 'cpu':
                    rgb, _ = texture_sample(self.target_mesh, ids, bary, 'nearest')
                    colour = torch.tensor(rgb[mask])
                else:
                    colour = self.target_sampler.sample(fi, visible_bary)
                pos = (np.asarray(self.mesh.vertices)[np.asarray(self.mesh.faces)[fi]] * bc[:, :, None]).sum(1)
                self.target_seconds += time.perf_counter() - start
                batch = dict(pos=torch.tensor(pos, dtype=torch.float32), face_id=torch.tensor(fi),
                    bary=torch.tensor(bc), colour=colour, _camera_ids=ids.copy(), _camera_bary=bary.copy())
                if key is not None:
                    batch['_camera_key'] = key
            self.frames += 1
            yield self.shade_target(batch, name)


def validation_subset(data, samples):
    """Keep the first visible pixels in their true screen positions for gates."""
    result = {key:value[:samples] for key,value in data.items() if not key.startswith('_camera_')}
    if '_camera_ids' in data:
        if data.get('_camera_device',False):
            ids=data['_camera_ids'].clone()
            foreground=torch.where(ids.flatten()>=0)[0]
            ids.view(-1)[foreground[samples:]]=-1
            result.update(_camera_ids=ids,_camera_bary=data['_camera_bary'].clone(),_camera_device=True)
            return result
        ids = cpu_array(data['_camera_ids']).copy()
        foreground = np.flatnonzero(ids >= 0)
        ids.flat[foreground[samples:]] = -1
        result['_camera_ids'] = ids
        result['_camera_bary'] = cpu_array(data['_camera_bary']).copy()
    return result
