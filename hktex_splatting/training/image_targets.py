"""Load a NeRF-synthetic image set as camera targets for HKTex/HKS training.

ImageViews converts each frame's camera-to-world matrix into the project's camera
record (position, target, vertical FOV) and loads its RGBA image at the training
resolution (box filter). The original HKTex loader re-centres every mesh on its
surface centroid and scales it so its longest extent is 2. The cameras get the same
similarity transform, computed from the training mesh file, so they stay aligned
with the normalised mesh. Similarity transforms keep the FOV.

Views looking (almost) straight up or down cannot be expressed as a world-up look-at;
ImageViews skips them and lists them in describe()['skipped_vertical_views'].

Target pixels are those with alpha >= alpha_threshold (default 0.99). Silhouette
pixels blend object and background, so they are excluded, as are pixels where the
training mesh covers more than the image does.

LitViews loads relighting presets (linear radiance targets with a per-pixel
shading multiplier, stored as .npy at the training resolution) for
--lighting precomputed; see its docstring for the folder contract.
"""
import json
import math
from pathlib import Path

import numpy as np


def mesh_normalisation(mesh_path):
    """Translation and scale that hktex.utils.mesh.load_mesh applies (normalise_size=True)."""
    from hktex.utils.mesh import load_mesh
    raw = load_mesh(str(mesh_path), show=False, merge_tex=True, normalise_size=False)
    return -np.asarray(raw.centroid, np.float64), 2.0/float(max(raw.extents))


class UnrepresentableCamera(ValueError):
    """A camera looking (almost) straight up or down: the world-up look-at switches its up
    hint there (camera_raster.perspective_camera_basis), so it cannot reproduce the roll."""


def frame_camera(meta, frame, name, resolution, translation, scale, width, height):
    """Camera record for one NeRF frame, mapped into the normalised mesh space."""
    from hktex_splatting.utils.reference_assets import _camera_from_record
    c2w = np.asarray(frame['transform_matrix'], np.float64)
    fov_x = float(meta['camera_angle_x'])
    fov_y = 2*math.atan(math.tan(fov_x/2)*height/width)
    position = (c2w[:3, 3] + translation)*scale
    forward = -c2w[:3, 2]/np.linalg.norm(c2w[:3, 2])
    if abs(forward[1]) > 0.99:
        raise UnrepresentableCamera('Camera %s looks along the world up axis' % name)
    record = dict(position=position.tolist(), target=(position + forward).tolist(),
                  fov_y_degrees=math.degrees(fov_y), source=frame['file_path'])
    camera = _camera_from_record(record, name, resolution)
    # Check the derived up vector matches the rendered camera (world-up look-at).
    if float(np.asarray(camera['up']) @ c2w[:3, 1]) < 0.999:
        raise ValueError('Camera %s up vector differs from the rendered camera' % name)
    return camera


class ImageViews:
    """Square RGBA target images and cameras from one transforms_<split>.json split."""
    def __init__(self, folder, split, resolution, mesh_path, *, alpha_threshold=0.99, normalisation=None):
        from PIL import Image
        folder = Path(folder)
        meta = json.loads((folder/('transforms_%s.json' % split)).read_text())
        translation, scale = normalisation or mesh_normalisation(mesh_path)
        self.folder, self.split, self.resolution = folder, split, resolution
        self.alpha_threshold = alpha_threshold
        self.translation, self.scale = translation, scale
        self.names, self.cameras, rgb, alpha = [], {}, [], []
        self.skipped = []   # near-vertical views (UnrepresentableCamera); names keep the frame index
        for i, frame in enumerate(meta['frames']):
            image = Image.open(folder/(frame['file_path'] + '.png')).convert('RGBA')
            width, height = image.size
            if width != height:
                raise ValueError('Image targets currently require square images')
            name = '%s_%03d' % (split, i)
            try:
                self.cameras[name] = frame_camera(meta, frame, name, resolution, translation, scale, width, height)
            except UnrepresentableCamera:
                self.skipped.append(name)
                continue
            small = np.asarray(image.resize((resolution, resolution), Image.BOX), np.float32)/255
            rgb.append(small[..., :3])
            alpha.append(small[..., 3])
            self.names.append(name)
        self.rgb = np.stack(rgb)          # [V, H, W, 3] sRGB in [0, 1], top-down rows
        self.alpha = np.stack(alpha)      # [V, H, W]
        self.index = {n: i for i, n in enumerate(self.names)}

    def device_tensors(self, device):
        """Cached device (rgb, alpha mask) tensors."""
        import torch
        if getattr(self, '_device', None) != device:
            self._rgb_device = torch.as_tensor(self.rgb, device=device)
            self._mask_device = torch.as_tensor(self.alpha >= self.alpha_threshold, device=device)
            self._device = device
        return self._rgb_device, self._mask_device

    def describe(self):
        """JSON-serialisable summary of the views."""
        return dict(folder=str(self.folder.resolve()), split=self.split, views=len(self.names),
                    skipped_vertical_views=self.skipped,
                    resolution=self.resolution, alpha_threshold=self.alpha_threshold,
                    normalisation_translation=self.translation.tolist(), normalisation_scale=self.scale,
                    target='image sRGB pixels (box-filtered), alpha-masked; no texture lookup')


def lit_preset_arrays(folder, split, resolution):
    """Load one lit preset's linear target, alpha and shading arrays (no resizing)."""
    folder = Path(folder)
    arrays = {}
    for key, stem, channels in (('rgb', 'rgb_linear', 3), ('alpha', 'alpha', None), ('shading', 'shading', 3)):
        path = folder/('%s_%d_%s.npy' % (stem, resolution, split))
        value = np.load(path).astype(np.float32)
        shape = value.shape[1:]
        expected = (resolution, resolution) + ((channels,) if channels else ())
        if shape != expected:
            raise ValueError('%s has shape %s; expected [V, %s]' % (path, value.shape, ', '.join(map(str, expected))))
        if not np.isfinite(value).all():
            raise ValueError('%s contains nonfinite values' % path)
        arrays[key] = value
    if not len(arrays['rgb']) == len(arrays['alpha']) == len(arrays['shading']):
        raise ValueError('Lit preset %s/%s arrays disagree on the view count' % (folder, split))
    return arrays


def albedo_arrays(folder, split, resolution):
    """Albedo ground truth (linear) and its alpha, for relighting evaluation."""
    folder = Path(folder)
    albedo = np.load(folder/('albedo_%d_%s.npy' % (resolution, split))).astype(np.float32)
    alpha = np.load(folder/('alpha_%d_%s.npy' % (resolution, split))).astype(np.float32)
    if albedo.shape[1:] != (resolution, resolution, 3) or alpha.shape != albedo.shape[:3]:
        raise ValueError('Albedo ground truth in %s has unexpected shapes' % folder)
    return albedo, alpha


class LitViews:
    """Lit presets with shared cameras: linear targets plus a per-pixel shading multiplier.

    Each preset folder holds transforms_{split}.json and, at the training
    resolution, rgb_linear_R_{split}.npy [V,R,R,3], alpha_R_{split}.npy [V,R,R]
    and shading_R_{split}.npy [V,R,R,3] with target ~= albedo * shading.
    Rows are top-down, as in the PNG images. Every preset contributes its own
    views, named '<preset>/<split>_<index>', ordered view-major (all presets of
    view 0, then view 1, ...). Cameras must be identical across presets.
    Same interface as ImageViews (cameras, names, index, device_tensors), plus
    device_shading.
    """
    def __init__(self, folders, split, resolution, mesh_path, *, alpha_threshold=0.99, normalisation=None,
                 basis=False, learned_light_geometry=False):
        folders = [Path(f) for f in folders]
        if not folders:
            raise ValueError('LitViews needs at least one preset folder')
        self.presets = [f.name for f in folders]
        if len(set(self.presets)) != len(self.presets):
            raise ValueError('Lit preset folder names must be distinct: %s' % self.presets)
        translation, scale = normalisation or mesh_normalisation(mesh_path)
        self.folders, self.split, self.resolution = folders, split, resolution
        self.alpha_threshold = alpha_threshold
        self.translation, self.scale = translation, scale
        metas = [json.loads((f/('transforms_%s.json' % split)).read_text()) for f in folders]
        reference = metas[0]
        for folder, meta in zip(folders[1:], metas[1:]):
            same = (len(meta['frames']) == len(reference['frames']) and
                    float(meta['camera_angle_x']) == float(reference['camera_angle_x']) and
                    all(np.allclose(a['transform_matrix'], b['transform_matrix'], atol=1e-6)
                        for a, b in zip(meta['frames'], reference['frames'])))
            if not same:
                raise ValueError('Lit preset %s uses different %s cameras from %s' % (folder, split, folders[0]))
        loaded = [lit_preset_arrays(f, split, resolution) for f in folders]
        count = len(reference['frames'])
        for folder, arrays in zip(folders, loaded):
            if len(arrays['rgb']) != count:
                raise ValueError('Lit preset %s has %d %s views; transforms list %d' % (folder, len(arrays['rgb']), split, count))
        cameras = [frame_camera(reference, frame, '%s_%03d' % (split, i), resolution, translation, scale,
                                resolution, resolution) for i, frame in enumerate(reference['frames'])]
        self.names, self.cameras, self.view_of, self.preset_of = [], {}, {}, {}
        rgb, alpha, shading = [], [], []
        for i, camera in enumerate(cameras):
            for p, (preset, arrays) in enumerate(zip(self.presets, loaded)):
                name = '%s/%s_%03d' % (preset, split, i)
                self.cameras[name] = dict(camera, view=name)
                self.view_of[name], self.preset_of[name] = i, preset
                self.names.append(name)
                rgb.append(arrays['rgb'][i]); alpha.append(arrays['alpha'][i]); shading.append(arrays['shading'][i])
        self.camera_count = count
        self.basis = None
        if basis:
            # Linear shading basis for learned lighting: shading == basis @ coefficients.
            blocks = [np.load(f/('shading_basis_%d_%s.npy' % (resolution, split))).astype(np.float32) for f in folders]
            self.basis_terms = [json.loads((f/'shading_basis.json').read_text())['terms'] for f in folders]
            self.gt_coefficients = [np.asarray(json.loads((f/'shading_basis.json').read_text())['gt_coefficients']) for f in folders]
            self.light_counts = [len(t)-9 for t in self.basis_terms]
            width = 9+max(self.light_counts)
            for f, b, t in zip(folders, blocks, self.basis_terms):
                if b.shape != (count, resolution, resolution, len(t)) or t[:9] != ['sky_sh_%d' % k for k in range(9)]:
                    raise ValueError('Shading basis in %s does not match its views/terms' % f)
            self.basis = np.stack([np.pad(blocks[p][i], ((0, 0), (0, 0), (0, width-blocks[p].shape[-1])))
                                   for i in range(count) for p in range(len(folders))])
            if learned_light_geometry:
                # The stored light columns encode the true light directions/positions and shadows.
                # With learned geometry LearnedLighting rebuilds them, so never expose these.
                self.basis[..., 9:] = 0
        self.learned_light_geometry = bool(learned_light_geometry)
        self.light_geometry = None    # per-camera surface samples, attached by train_surface
        self.light_visibility = None  # [P*V, H, W, Lmax] shadow bits for the current light estimate
        self.preset_index = np.asarray([self.presets.index(self.preset_of[n]) for n in self.names], np.int64)
        self.camera_index = np.asarray([self.view_of[n] for n in self.names], np.int64)  # view k -> camera
        self.rgb = np.stack(rgb)          # [P*V, H, W, 3] linear radiance, top-down rows
        self.alpha = np.stack(alpha)      # [P*V, H, W]
        self.shading = np.stack(shading)  # [P*V, H, W, 3] per-pixel shading multiplier
        self.index = {n: i for i, n in enumerate(self.names)}

    def name(self, preset, view):
        """View name '<preset>/<split>_<index>'."""
        return '%s/%s_%03d' % (preset, self.split, view)

    def device_tensors(self, device):
        """Cached device (rgb, alpha mask) tensors; also caches shading and basis."""
        import torch
        if getattr(self, '_device', None) != device:
            self._rgb_device = torch.as_tensor(self.rgb, device=device)
            self._mask_device = torch.as_tensor(self.alpha >= self.alpha_threshold, device=device)
            self._shading_device = torch.as_tensor(self.shading, device=device)
            self._basis_device = None if self.basis is None else torch.as_tensor(self.basis, device=device)
            self._device = device
        return self._rgb_device, self._mask_device

    def device_shading(self, device):
        """Cached device per-pixel shading [P*V, H, W, 3]."""
        self.device_tensors(device)
        return self._shading_device

    def device_basis(self, device):
        """Cached device shading basis, or None without one."""
        self.device_tensors(device)
        return self._basis_device

    def describe(self):
        """JSON-serialisable summary of the lit views."""
        return dict(folders=[str(f.resolve()) for f in self.folders], presets=self.presets, split=self.split,
                    cameras=self.camera_count, views=len(self.names), view_order='view-major (all presets per camera)',
                    resolution=self.resolution, alpha_threshold=self.alpha_threshold,
                    normalisation_translation=self.translation.tolist(), normalisation_scale=self.scale,
                    shading_range=[float(self.shading.min()), float(self.shading.max())],
                    shading_basis=None if self.basis is None else dict(terms=self.basis_terms, width=int(self.basis.shape[-1])),
                    target='precomputed linear radiance; rendered = albedo * per-pixel shading; alpha-masked; no texture lookup')
