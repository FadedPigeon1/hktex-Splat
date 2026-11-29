"""Load recorded training cameras and derive the fixed held-out views."""

from copy import deepcopy

from hktex_splatting.utils.experiment_io import CAMERAS, VIEWS


def camera(view, resolution, path=CAMERAS):
    """Load one recorded view at the requested square resolution."""
    from hktex_splatting.utils.reference_assets import _camera_from_record, read_json

    return _camera_from_record(read_json(path)["views"][view], view, resolution)


def cameras(path=None, *, resolution=500):
    """Load the four training views with one JSON read and add two held-out views."""
    import numpy as np

    from hktex_splatting.utils.reference_assets import _camera_from_record, read_json

    records = read_json(CAMERAS if path is None else path)["views"]
    views = {view: _camera_from_record(records[view], view, resolution) for view in VIEWS}

    # Both methods evaluate the same fixed rotations around the look-at target.
    for name, base, angle in (("heldout_left", "side", 27), ("heldout_right", "three_quarter", -31)):
        heldout = deepcopy(views[base])
        target = np.array(heldout["target"])
        displacement = np.array(heldout["position"]) - target
        theta = np.deg2rad(angle)
        cos_theta, sin_theta = np.cos(theta), np.sin(theta)
        rotation = np.array([[cos_theta, 0, sin_theta], [0, 1, 0], [-sin_theta, 0, cos_theta]])
        heldout["position"] = (rotation @ displacement + target).tolist()
        views[name] = _camera_from_record(heldout, name, resolution)
    return views
