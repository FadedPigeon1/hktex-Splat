"""Render a saved original HKTex checkpoint as an unlit camera reference.

Raster visibility supplies surface points for the original pointwise inference.
This standalone command records the rendered image, visibility and timing.
It is a comparison baseline, separate from the HKS training/rendering path.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from hktex_splatting.utils.experiment_io import CAMERAS
from hktex_splatting.utils.reference_assets import (
    EXPERIMENT,
    ROOT,
    camera,
    check_repetitions,
    common_parser,
    geometry_digest,
    raster_surface,
    require_gpu_allocation,
    runtime_cache_environment,
    save_npy,
    save_png,
    save_surface,
    sha256,
    stats,
    write_json,
)


def render(args):
    started = time.perf_counter()
    check_repetitions(args)
    experiment = getattr(args, "experiment", EXPERIMENT)
    support_cache = getattr(args, "kernel_face_cache", None)
    os.chdir(ROOT)
    runtime_cache_environment(args.output)
    require_gpu_allocation()
    import numpy as np
    import torch
    from interactive_density_knn import load_datamodule_and_trainer_only
    from hktex.modules.heat_kernel_texture_knn import HeatKernelTextureKNN
    from hktex.modules.eigen_albo_knn import EigenAlboInterpolationKNN
    import_s = time.perf_counter() - started
    c = camera(args.view, args.resolution, args.cameras)
    args.output.mkdir(parents=True, exist_ok=False)
    config_path = experiment / "configs/parsed.yaml"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    sync = torch.cuda.synchronize
    sync(); t = time.perf_counter()
    cfg, _, trainer = load_datamodule_and_trainer_only(
        argparse.Namespace(config=str(config_path)),
        extras=["trainer.eigen_albo.error_if_not_precomputed=true",
                "optim.iters=0", "optim.save_model=false", "optim.save_logs=false"])
    sync(); reconstruction_s = time.perf_counter() - t
    if not isinstance(trainer.model, HeatKernelTextureKNN) or not isinstance(trainer.eigalbo_interp, EigenAlboInterpolationKNN):
        raise TypeError("Checkpoint configuration did not construct original KNN HKTex")
    checkpoint = experiment / "ckpts/model.pt"
    if cfg.optim.save_model_name != checkpoint.name:
        raise ValueError("Saved configuration points at a different checkpoint")
    original_vertices = trainer.mesh.verts.detach().cpu().numpy().copy()
    original_faces = trainer.mesh.faces.detach().cpu().numpy().copy()
    original_digest = geometry_digest(original_vertices, original_faces)
    sync(); t = time.perf_counter()
    trainer.model.load_torch(str(checkpoint)); trainer.model.eval()
    sync(); checkpoint_s = time.perf_counter() - t
    outer_k, inner_k = trainer.model.cfg.knn_outer_k, trainer.model.cfg.knn_inner_k
    vertices = trainer.mesh.verts.detach().cpu().numpy()
    faces = trainer.mesh.faces.detach().cpu().numpy()
    digest = geometry_digest(vertices, faces)
    if not np.array_equal(original_faces, faces):
        raise ValueError("Checkpoint changed source mesh topology/face order")
    geometry_delta = float(np.max(np.abs(vertices-original_vertices)))
    if geometry_delta > .001:
        raise ValueError(f"Checkpoint/source geometry deviation exceeds 0.001 normalized units: {geometry_delta}")
    checkpoint_digest = sha256(checkpoint)
    config_digest = sha256(config_path)
    if support_cache is not None:
        with np.load(support_cache, allow_pickle=False) as cache:
            identity = json.loads(str(cache["metadata_json"].item()))
        expected = {"mesh_geometry_sha256": digest,
                    "checkpoint_sha256": checkpoint_digest,
                    "parsed_config_sha256": config_digest}
        if any(identity[key] != value for key, value in expected.items()):
            raise ValueError("Model/geometry differs from the existing splat cache")
    sync(); t = time.perf_counter()
    with torch.no_grad():
        trainer.prepare_knn(save_barycentric=False)
    sync(); preparation_s = time.perf_counter() - t

    @torch.no_grad()
    def frame():
        t = time.perf_counter()
        ids, barys, depth = raster_surface(vertices, faces, c, args.raster_backend)
        raster_s = time.perf_counter() - t
        sync(); t = time.perf_counter()
        covered = ids >= 0
        selected_ids = torch.as_tensor(ids[covered], device=trainer.mesh.faces.device, dtype=torch.int32)
        selected_barys = torch.as_tensor(barys[covered], device=trainer.mesh.verts.device,
                                        dtype=trainer.mesh.verts.dtype)
        output = np.zeros((*ids.shape, 3), np.float32)
        # Keep batches bounded for native KNN, but transfer inputs/results only
        # once per frame instead of synchronizing the CPU after every batch.
        values = torch.empty((len(selected_ids), 3), device=trainer.mesh.verts.device,
                             dtype=torch.float32)
        for start in range(0, len(selected_ids), args.batch_size):
            batch = slice(start, start + args.batch_size)
            fi, bc = selected_ids[batch], selected_barys[batch]
            pts = trainer.mesh.barycentric_to_cartesian(bc, trainer.mesh.get_face_vertices(fi))
            # Original inference calls, including original KNN, weights, blend,
            # normalization, mean color, clamp and optional output network.
            info = trainer.model.prepare_points(mesh=trainer.mesh,
                eigalbo_interp=trainer.eigalbo_interp, face_ids=fi, barys=None, pts=pts)
            colors, _, _, _ = trainer.model.diffuse_heat_kernels(
                eigalbo_interp=trainer.eigalbo_interp, pts_info=info)
            values[batch] = trainer.model(colors)
        output[covered] = values.cpu().numpy()
        sync(); evaluation_s = time.perf_counter() - t
        if not np.isfinite(output).all():
            raise ValueError("Nonfinite full HKTex output")
        return output, ids, barys, depth, raster_s, evaluation_s

    try:
        warm_t = time.perf_counter()
        for _ in range(args.warmup_runs):
            result = frame()
        warm_s = time.perf_counter() - warm_t
        startup_s = time.perf_counter() - started
        samples, raster_samples, evaluation_samples = [], [], []
        for _ in range(args.benchmark_runs):
            sync(); t = time.perf_counter()
            result = frame()
            sync(); samples.append(time.perf_counter() - t)
            raster_samples.append(result[-2]); evaluation_samples.append(result[-1])
    finally:
        trainer.reset_knn()
    rgb, ids, barys, depth, _, _ = result
    save_npy(args.output / "rgb.npy", rgb)
    save_png(args.output / "rgb.png", rgb)
    save_surface(args.output, ids, barys, depth)
    report = {"method": "hktex_full", "inference": __doc__, "full_original_texture_inference": True,
              "lit_mitsuba_path_render": False, "camera_dependent_kernel_pruning": False,
              "triangle_support_restriction": False, "available_model_kernels": int(trainer.model.N_sources),
              "knn_outer_k": outer_k, "knn_inner_k": inner_k,
              "power_diffused_diracs": trainer.model.cfg.power_diffused_diracs,
              "color_space": "srgb_encoded",
              "appearance": "unlit model RGB; training was encoded source RGB/255; no extra gamma",
              "camera": c, "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_digest,
              "parsed_config_sha256": config_digest,
              "kernel_face_cache": str(support_cache) if support_cache is not None else None,
              "geometry_sha256": digest, "gpu_model": torch.cuda.get_device_name(),
              "original_normalized_geometry_sha256": original_digest,
              "checkpoint_geometry_max_coordinate_delta": geometry_delta,
              "geometry_note": "Original checkpoint load_state_dict also loads embedded mesh buffers; compressed float16 buffers may differ slightly from normalized source GLB. Original UV uses the real normalized source geometry. Silhouette/depth alignment must be checked.",
              "timings": {"startup_s": startup_s, "imports_cuda_s": import_s,
                          "model_reconstruction_s": reconstruction_s, "checkpoint_load_s": checkpoint_s,
                          "knn_preparation_s": preparation_s, "warmup_s": warm_s,
                          "frame": stats(samples), "raster_visibility": stats(raster_samples),
                          "kernel_evaluation": stats(evaluation_samples)},
              "raster_backend": args.raster_backend,
              "timing_scope": "CPU full-mesh raster plus GPU full inference, transfers and RGB assembly; synchronized; excludes setup and file encoding"}
    write_json(args.output / "metadata.json", report)
    return report


def main():
    p = common_parser(__doc__)
    p.set_defaults(cameras=CAMERAS)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--experiment", type=Path, default=EXPERIMENT,
                   help="Saved experiment to render; defaults to the original Converse baseline")
    p.add_argument("--kernel-face-cache", type=Path,
                   help="Optionally verify checkpoint/config/geometry identity against a matching HKS cache")
    args = p.parse_args()
    if args.batch_size < 1:
        p.error("batch-size must be positive")
    render(args)


if __name__ == "__main__":
    main()
