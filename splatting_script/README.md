# HKS training, benchmark and reconstruction commands

Use lowercase `splatting_script` module names from the repository root with the
HKS environment activated. See the [HKS README](../hktex_splatting/README.md) for
installation, required mesh/spectral assets, lighting and implementation details.
Original HKTex's own experiment entry point remains `optimisation.py`.

## Layout

| Path | Contents |
| --- | --- |
| `experiments/train_surface.py` | Main entry point: paired native HKTex / HKS adaptive training (`--preset compare-128` or `splat-128`). |
| `experiments/geodesic_capture.py` | Optional `--trace-diagnostics` instrumentation used by `train_surface`. |
| `experiments/progress.py` | Live per-worker progress that `train_surface` reads from each worker's `trajectory.jsonl`. |
| `benchmarks/` | `compare_rendering`, `compare_ray_training`, `camera_scaling` (see below). |
| `reconstruction/` | Image-based mesh reconstruction: `photos_to_hks` (one command, photos to trained HKS), `import_nerf_synthetic`, `render_multiview`, `run_2dgs`, `extract_mesh`, `prepare_mesh`; `twodgs/` is vendored upstream 2D Gaussian Splatting (see `twodgs/UPSTREAM.md`). |
| `relighting/` | Relighting tools: `render_lit` (renders the lit preset datasets; `check`, `calibrate`, `render`, `presets` subcommands), `shading_maps` (shading and basis maps), `prt` (PRT transfer and light visibility), `sh` (spherical harmonics); torch self-tests `check_light_geometry` (learned light geometry, GPU), `check_principled` (`--material principled`), `check_env_shading` (`--env-map`, `--material-channels`); CPU preview reports `glossy_report`, `chrome_report`. |
| `configs/` | Per-asset `<asset>_training.yaml` recipes (each one is a `--asset` choice), the `converse_boundary_stop.yaml` preset overlay and `authors_source.json`. |

## Recommended: adaptive camera training with lighting

The current `compare-128` preset compares native HKTex with spectral-support HKS
using fresh GPU triangle rasterization, shared targets and analytic GGX lighting,
original optimizers and original density policies. `splat-128` is the same recipe
with kernel-driven footprint support (tau=1e-2, no weight floor, shared corner heats). `hybrid` means HKS; it does
not select conventional 2D Gaussian Splatting. The field evaluation changes,
while original HKTex source files remain intact.

**Kernel budget.** The training configs keep the upstream density formulas
(schedule scales with `--iterations`, densification cap = 5 x initial kernels).
`--kernel-budget author` (default) is the **main experiment**: HKS against the
original HKTex on the original's own recipe, so the two arms may end with
different kernel counts. `--kernel-budget fixed` caps growth at the initial
count, a controlled speed comparison at equal size. Runs made before
2026-12-12 with 5000 kernels used a cap of 5000, which is the `fixed` budget.

```bash
# Preview only: no Torch import or GPU work.
python -B -m splatting_script.experiments.train_surface \
  --preset compare-128 --asset converse

# Initialize and verify both implementations; no training loop.
python -B -m splatting_script.experiments.train_surface \
  --preset compare-128 --asset converse --verify-only --execute

# Short training smoke check.
python -B -m splatting_script.experiments.train_surface \
  --preset compare-128 --asset converse --iterations 40 --kernels 1000 \
  --execute --output experiments/converse_lighting_smoke

# Full comparison: 5,000 initial kernels, 5,000 updates per method.
python -B -m splatting_script.experiments.train_surface \
  --preset compare-128 --asset converse \
  --execute --output experiments/converse_lighting_full
```

Use a new output directory for each execution. Initialization and gates already
run before full training; a separate manual `INITIAL` variable is unnecessary.
Replace `converse` with a prepared configured asset. The preparation CLI supports
fewer assets than the training CLI; selecting an asset does not obtain its mesh.
The provided bowl is unrun because it lacks the required color texture.

Useful explicit overrides:

| Option | Effect |
| --- | --- |
| `--backend hybrid` | Train/verify HKS only. |
| `--backend native` | Train/verify native HKTex only. |
| `--resolution 256` | Override image resolution; check GPU memory and correctness first. |
| `--lighting none` | Unlit material RGB instead of analytic GGX. |
| `--lighting diffuse` | Analytic diffuse-only lighting. |
| `--material-roughness 0.2` | Change fixed GGX roughness, not a learned material parameter. |
| `--light-direction 0.3 0.8 0.6` | Set the world-space surface-to-light direction. |
| `--support-domain spectral` | Pixel-driven rasterized HKTex (per-pixel KNN) instead of footprint splatting. |
| `--no-gate-reuse` | Rerun the full initial gate in the train job instead of reusing the passed verify gate. |

The preset uses a shared boundary-stop overlay and bounded initial native
approximation, both recorded in receipts. Independent implementation/gradient
checks remain strict. An initial quality allowance does not guarantee final PSNR.
Without a preset, the CLI defaults are surface supervision, footprint support
(tau=1e-2) and no lighting. Do not infer the preset from the entry point's filename.

## Reports, checkpoints and images

Adaptive `train_surface` runs retain `comparison.md`, workflow/worker JSON,
provenance, verification receipts, logs, kernel-count trajectories and checkpoint
archives. These are reproducibility records, not a resume interface. They are
kept under the selected output directory, which is excluded from source publishing.
This workflow does not automatically export comparison PNGs. The preset disables
original training plots; renderer-benchmark image exports are a separate workflow.

Use training interval, whole-process time and forward-only latency for their
respective scopes. Compare PSNR and final kernel counts alongside time/memory.
A completed run alone is not evidence of a speedup or dense native equivalence.
Shared analytic lighting is not ray tracing or the complete original Mitsuba run.

## Profile separately

```bash
python -B -m splatting_script.experiments.train_surface \
  --preset compare-128 --asset converse --iterations 160 \
  --profile-start 100 --profile-steps 8 --execute \
  --output experiments/converse_lighting_profile
```

This records synchronized stage diagnostics with overhead. Nested stages overlap;
do not add them or use the profiled run for speedup claims. The above short
window does not profile later density events. To examine those, choose enough
updates and a window covering the configured controller schedule.

## Photos to HKS in one command

`photos_to_hks` runs the whole chain below for a folder of posed RGBA photos in
NeRF-synthetic layout (`transforms_train.json`, `transforms_test.json`, PNGs), such as
a Blender NeRF export or `data/nerf_synthetic/<scene>`:

```bash
# See the plan and which stages are already done (CPU only, starts nothing):
python -B -m splatting_script.reconstruction.photos_to_hks --images data/nerf_synthetic/lego

# Run the pending stages on a GPU node. Stage the environment first (below):
source splatting_script/stage_env.sh
$HKTEX_PY -B -m splatting_script.reconstruction.photos_to_hks --images data/nerf_synthetic/lego --execute
```

**Stage the environment on the GPU node.** Importing torch, Mitsuba etc. from the
shared `/scratch` filesystem takes 80–400 s per Python process, and a workflow starts
several. `source splatting_script/stage_env.sh` extracts the packed environment
(`hktex_env.tar`, 15 GB) once per job into the node-local `$TMPDIR` (about 11 s; Slurm
removes it at job end) and sets `$HKTEX_PY`; imports then take about 4 s and every
worker inherits the staged interpreter. On the 60k-face lego, an HKS photo run went
from about 20 minutes end to end to 210 s with identical results. Repack the tar after
changing the live environment.

| Stage | Output (NAME = folder name or `--name`) |
|---|---|
| import | `experiments/NAME_multiview`: cameras rotated to y-up when the scene is z-up (auto-detected), at most 20 test views, images symlinked |
| 2dgs | `experiments/NAME_2dgs_<K>k` (K = `--gs-iterations` / 1000, default 30): 2DGS training and TSDF mesh |
| mesh | `data/NAME_recon/prepared/`: cleaned mesh decimated to `--faces` (20,000), then `--relax` (3) rounds of tangential relaxation that remove sliver triangles |
| register | `splatting_script/configs/NAME_recon_training.yaml` (the `teapot_recon` recipe plus the tracer bound), `data/NAME_recon/cameras.json`, `data/NAME_recon/asset.json` (mesh checksum) |
| spectral | the spectral archive beside the mesh |
| train | `experiments/NAME_recon_images`: original HKTex and HKS trained from the photos (`--backend hybrid` for HKS only) |

Finished stages are skipped, so rerunning resumes after an interruption; delete a
stage's output to redo it. `--stop-after mesh` stops early. Arguments after `--` go
to `train_surface`; `--asset` names a second mesh size from the same 2DGS run
(e.g. `--asset lego_recon_60k --faces 60000`). Afterwards the asset works anywhere: `train_surface --asset NAME_recon`.
Logs go to `experiments/NAME_recon_pipeline_logs/`. Photo runs save prediction | photo
PNGs of the first six held-out views in `<run>/hybrid_train/heldout_views/`.

Robustness for reconstructed meshes (all automatic):

- **Bounds.** For photos without a render receipt, `extract_mesh` bounds the TSDF grid by
  the opaque 2DGS Gaussians inside the photos' visual hull. 2DGS keeps dark background
  floaters (43% of the opaque Gaussians for lego), which otherwise made the grid 3.5x coarser.
- **Slivers.** Marching-cubes meshes decimated only lightly keep needle triangles. They make
  the cotangent Laplacian ill-conditioned (invalid heat kernels) and can trap the original
  geodesic tracer, whose default step bound is unlimited. `prepare_mesh --relax 3` removes
  them (lego 60k: faces with a corner below 1 degree 792 -> 11).
- **Tracer bound.** Generated configs set `trainer.tracer.max_iterations: 10000`;
  `hktex_splatting/training/trace_guard.py` then keeps a kernel whose geodesic move fails at
  its previous position (recorded as `trace_guard.restored_kernel_moves`).

**View-dependent colour.** `--view-dependence sh1|sh2` (photo runs without lighting, both
backends) adds 3 or 8 real spherical-harmonic coefficients per colour to every kernel,
initialised to 0, and renders base + SH(view direction) . coefficients. One colour per
surface point cannot reproduce highlights that move with the camera.

## Image-based reconstruction workflow (individual steps)

Reconstruct a mesh from rendered images with 2D Gaussian Splatting, then train
HKTex/HKS appearance on it directly from those images. Every step except
`prepare_mesh` needs a GPU node; use `--help` on each module for all options.
`photos_to_hks` (above) runs these steps for you; `import_nerf_synthetic` converts a
z-up Blender scene into the y-up convention the later steps expect.

```bash
# 1. Render a NeRF-synthetic dataset (transforms_{train,test}.json, RGBA PNGs,
#    render_receipt.json) from a textured mesh with Mitsuba (cuda_ad_rgb).
#    Defaults: 100 train / 20 held-out test views, 800 px, 256 spp.
python -B -m splatting_script.reconstruction.render_multiview \
  --mesh data/teapot/prepared/teapot.glb --out experiments/teapot_multiview

# 2. Train vendored 2DGS (--eval keeps test views held out), export held-out
#    renders and call extract_mesh; writes <out>/mesh/fuse{,_post}.ply and
#    reconstruction_summary.json (wall times, held-out PSNR).
python -B -m splatting_script.reconstruction.run_2dgs \
  --data experiments/teapot_multiview --out experiments/teapot_2dgs_30k --iterations 30000

# 3. (Optional; run_2dgs already calls it) Re-extract with other TSDF settings.
#    GPU TSDF fusion of 2DGS median depth, replacing 2DGS's Open3D step.
python -B -m splatting_script.reconstruction.extract_mesh \
  --model experiments/teapot_2dgs_30k --data experiments/teapot_multiview \
  --min-views 10 --out-dir experiments/teapot_2dgs_30k/mesh_mv10_t4

# 4. Clean, decimate (default 20,000 faces) and optionally score against the
#    ground truth (--gt); writes <name>.glb (grey placeholder texture), <name>.ply
#    and prepare_receipt.json.
python -B -m splatting_script.reconstruction.prepare_mesh \
  --mesh experiments/teapot_2dgs_30k/mesh_mv10_t4/fuse_post.ply \
  --out data/teapot_recon/prepared --name teapot_recon \
  --gt data/teapot/prepared/teapot.glb

# 5. Precompute the spectral archive for the new asset (see the HKS README).
python -B -m hktex_splatting.prepare_assets --asset teapot_recon --precompute --execute

# 6. Train appearance from the images: train split supervises, test split evaluates.
python -B -m splatting_script.experiments.train_surface \
  --preset splat-128 --asset teapot_recon --backend both --lighting none \
  --image-dataset experiments/teapot_multiview \
  --execute --output experiments/teapot_recon_images
```

`--image-dataset` requires camera supervision, nvdiffrast, GPU targets,
`--lighting none` and a `transforms_train.json`; the preset supplies the first
three. A new asset also needs `configs/<asset>_training.yaml`, a
`data/<asset>/cameras.json` and either an entry in `hktex_splatting/prepare_assets.py` or a
`data/<asset>/asset.json` record (`photos_to_hks` writes all three).

### Relighting: learn albedo from lit presets

```bash
python -B -m splatting_script.experiments.train_surface \
  --preset splat-128 --asset teapot_recon --backend both --lighting precomputed \
  --lit-datasets experiments/teapot_lit/day experiments/teapot_lit/sunset \
  --relight-eval experiments/teapot_lit/night \
  --execute --output experiments/teapot_relight
```

The field learns linear albedo; every pixel renders as `albedo * S` with the
preset's precomputed shading `S` (`shading_128_*.npy`). `--lit-datasets` folders
are training presets (each adds its own train views and targets);
`--relight-eval` folders are held out and used only on the test split.
`--albedo-eval DIR` names the albedo ground truth (`albedo_128_test.npy`,
`alpha_128_test.npy`); by default a sibling `albedo/` folder of the first lit
dataset is used when present. These options require `--lighting precomputed`,
camera supervision, nvdiffrast, GPU targets, `--resolution 128` and no
`--image-dataset`; the workflow forwards them to every worker and records file
hashes in the manifests.

Each training worker's `result.json` gains `relighting_evaluation`: per
training preset and per held-out preset test PSNR (albedo predicted once per
test camera, multiplied by that preset's `S`) and albedo PSNR against the
ground truth. PSNR is computed on linear values clipped to [0, 1] and on their
sRGB encoding; **sRGB is primary** (`psnr_db`). Pred/GT PNGs for the first three
test views of each preset, plus the predicted albedo (`albedo_pred_test.npy`),
go to `<run>/relighting/`. `heldout_surface_quality` keeps its old meaning
(linear, unclipped, over the training presets' test views).

### Learning the lighting

`--learn-lighting on` stops treating `S` as given. Per training preset the run
learns a 9-coefficient RGB sky (order-2 SH) and an RGB intensity per light,
jointly with the albedo: `S = basis @ coefficients`, where the basis
(`shading_basis_128_*.npy` from `splatting_script.relighting.shading_maps`)
holds the precomputed shadowed sky transfer (PRT) and one column per light.
`--learn-light-geometry on` also learns each sun direction and lamp position.
The light columns are then rebuilt per pixel from the surface position/normal,
and shadow rays are re-traced from the current estimate every
`--visibility-refresh` updates (default 100) on the PRT mesh (`--prt-transfer`).
The stored light columns, which encode the true geometry, are zeroed.
`--light-init search` (default) takes the first estimate from the training images:
only each preset's light count and types are given, and every light is the
ray-traced candidate (800 sphere directions, or lamp positions on a grid around
the mesh) that best explains the pixel luminance, refined on a finer local grid.
`--light-init perturbed` is a diagnostic that starts `--light-init-deg` degrees /
`--light-init-offset` bbox diagonals from the truth. Both are seeded and identical
in both arms; `splatting_script.relighting.check_light_geometry` self-tests the
geometry code (truth reproduction, recovery from both starts).

```bash
L=experiments/teapot_lit
python -B -m splatting_script.experiments.train_surface \
  --preset splat-128 --asset teapot_recon --backend both --lighting precomputed \
  --lit-datasets $L/day $L/sunset $L/night --relight-eval $L/overcast $L/golden_hour \
  --learn-lighting on --lighting-sky-l2 1e-4 --albedo-l1 1e-1 \
  --learn-light-geometry on \
  --execute --output experiments/teapot_relight_geometry
```

`--lighting-sky-l2` penalises the sky's l=2 band and `--albedo-l1` the kernel
colour residuals (piecewise-constant albedo prior). Albedo and lighting share a
per-channel scale, so albedo and held-out relit scores are reported after a
least-squares per-channel alignment (unaligned values are kept too).
`relighting_evaluation.lighting_estimate` compares the learned sky and
intensities with the truth and, with learned geometry, the start and final
direction error (degrees) and position error (bbox diagonals) of every light.

### Glossy materials (`--material principled`)

`--material principled` (default `lambert`, unchanged) treats the field output as the
base colour of a Mitsuba/Disney principled BSDF with one global roughness, metallic and
specular per object (sigmoid-parametrised, own Adam group `--material-lr`, same warm-up;
`--learn-material`, `--learn-metallic`, `--material-init-*`, `--material-diffuse burley|lambert`).
Per pixel: base·(1-metallic)·(Burley diffuse under the PRT sky + lights) + GGX/Smith/Schlick
specular per light (F0 = lerp(0.08·specular, base, metallic)) + a split-sum glossy sky
(SH sky prefiltered by exp(-l²α²) at the mirror direction, Karis' analytic DFG, Lagarde
specular occlusion from the PRT sky visibility); see `hktex_splatting/training/principled.py`.
It needs the light geometry: learned with `--learn-light-geometry on`, else fixed at the
truth (shadows traced once), plus per-pixel view directions. Held-out presets are rendered
with the learned material under their TRUE lighting (preset.json), after the scalar gauge
c (base·c, specular·c, lighting/c) is fitted on the base colour; unaligned scores and a
GT-albedo + GT-material ceiling (`model_upper_bound`, needs `material.json`) are kept.
`splatting_script.relighting.check_principled` self-tests gradients (float64 gradcheck),
the GGX lights against `shade_material`, the glossy sky against Monte Carlo and
bit-identity of the Lambert path with the original repository.

## Other retained workflows

| Entry point | Scope |
| --- | --- |
| `splatting_script.benchmarks.camera_scaling` | Paired adaptive training at multiple resolutions; use its preview/help to inspect propagated controls. |
| `splatting_script.benchmarks.compare_rendering` | Original-render versus HKS render-only comparison, not full training. `--support-domain` selects footprint (default) or spectral. |
| `splatting_script.benchmarks.compare_ray_training` | Original Mitsuba ray-traced training versus HKS on the authors' `multiview_hktex_knn_ray_small.yaml`. `--hks-support-domain footprint` for true splatting; `--loss-space author` (default) keeps the authors' log/gamma loss; their full protocol is `--kernels 5000 --iterations 3840`. |
| `splatting_script.experiments.train_surface --supervision surface` | Original mesh-sample supervision; no camera triangle rasterization. |

All execution (except `prepare_mesh`, `import_nerf_synthetic`, `render_lit presets` and the
preview reports) needs a usable NVIDIA CUDA GPU; Slurm is optional. Tools never
request allocations automatically. CPU previews need neither GPU nor prepared
assets. The retired graph support domain, the fixed-kernel benchmark chain
(`compare_backends`, `renderer_comparison`, `compare_training`, `pipeline_*`), the
resident selector reference stack and custom density/optimizer policies were
removed on 2026-12-12, along with `spectral_distances`, `native_reference`, the
`maintenance` package and the `benchmarks/legacy` package (its geodesic capture now lives
in `experiments/`); git history keeps them. Runtime safety checks and original density policies remain.

See the [current implementation/run guide](../hktex_splatting/README.md),
[architecture](../docs/HEAT_KERNEL_SPLATTING_ARCHITECTURE.md),
[profiler guide](../docs/BENCHMARK_PROFILER.md),
[work log](../docs/HKS_WORK_LOG.md) and
[cleanup/recovery record](../docs/HKS_RESULTS_CLEANUP.md). Earlier reports retain
historical commands; use the current READMEs for new runs.
