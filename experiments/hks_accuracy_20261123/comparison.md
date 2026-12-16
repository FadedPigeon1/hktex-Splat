# HKS speed and accuracy optimization — 2026-11-23

Implemented and GPU-validated an **opt-in global spectral-support HKS variant**
and bounded retries for the existing graph traversal. No native `hktex/` source
was changed in this task. No Python module was added, renamed or deleted.

## Fresh full-training result

Skull, 128×128, 5,000 initial kernels, 5,000 updates, seed0, A10040GiB. Both
methods use fresh nvdiffrast rasterization, GPU texture targets, original density
and optimizer policies, shared initialization and fixed analytic GGX lighting.
The shared boundary-stop overlay differs from the original default boundary
policy. This is the camera-supervised adapter, not the complete original Mitsuba
experiment or ray-traced lighting.

| Metric | Native HKTex | Spectral-support HKS |
|---|---:|---:|
| Training interval (s) | 114.578 | 89.548 |
| Complete training process (s) | 248.092 | 225.933 |
| Worker body excluding interpreter entry/source scan (s) | 245.803 | 222.836 |
| Forward median, visibility supplied (ms) | 10.329 | 6.764 |
| Held-out own-renderer PSNR (dB) | 26.281164 | 26.263656 |
| HKS weights evaluated by native field (dB) | — | 26.263626 |
| Peak allocated PyTorch memory (GiB) | 22.928 | 20.443 |
| Peak reserved PyTorch memory (GiB) | 37.227 | 37.273 |
| Final kernels | 5000 | 5000 |

Measured update-time ratio **1.280×**, complete
process ratio **1.098×**. HKS PSNR is **0.01751dB lower**, near parity rather than
better than native. The HKS own/native-field aggregate difference is only
0.000030dB at its final parameters. These are one-scene/seed measurements, not a
5× claim or evidence that every mesh benefits. Full raw report:
[skull_full/comparison.md](skull_full/comparison.md); numeric results in each
worker's `result.json` and this folder's `paired_summary.json`.

Initial model/RNG/sampler/evaluation receipts, control hashes and camera metadata
trajectories match between arms. Both passed strict initial GPU/eager/native
RGB/VJP checks, fixed-asset guards and optimizer-binding checks. Both replaced
density parameters at steps1000 and2000 and ended with5000 kernels; before/after
step counts alone do not expose intermediate pruning/densification transactions.
Profiling was disabled for these performance measurements. No overlapping GPU
diagnostic ran during this pair. Historical benchmark results were preserved.

## Implementation

`--support-domain graph` stays the default. Its existing per-source GPU traversal
retries 1024→2048→4096-face scratch rows within a bounded budget, then retains the
complete tensor fallback. These are neighborhood workspace sizes, not kernel
count limits. No overflowing row is silently truncated.

`--support-domain spectral` changes association to **pixel-driven global spectral
KNN inverted into kernel/triangle CSR**. It is not connectivity-only
kernel-centric discovery. Bounded float64 matrix distances select the configured
outer rank (50 here). The independent eager selector uses direct float64 cdist.
Canonical native source interpolation stabilizes discrete selection independently
of fused source-coefficient rounding. Only discrete selection is detached.

The pair union uses existing three-corner heat/Gram coefficients and kernel/tile
queues. The emitter masks each contribution against that pixel's own candidate
IDs; a neighbor belonging to another pixel cannot enter its top30. The existing
heat equations, sigmoid filtering, weighted RGB, custom backward, kernel motion,
optimizers and density controllers remain. No Gaussian primitives, learned-state
caching or fixed-camera reuse were introduced. Original source files are intact.

Float64 KNN is the same Euclidean policy but may differ from float32 FAISS near
cutoffs. Support stats' `approximate=False` means no graph-hop truncation; it is
NOT a dense bitwise-native identity certificate. Frozen full-view checks found
individual RGB differences up to0.04189, despite target-PSNR differences below
0.001dB. Existing approximation opt-in retains all GPU/eager/replay gates. It
never waives an implementation failure. Full trained quality must still be measured.

## Verification and rejected trials

- Strict 256-sample trained-skull check: RGB, all7 parameter VJPs, compact/full
  consistency, independent native field and native-candidate replay passed.
- Synthetic shared-triangle union:7 candidates/pixel versus16 per triangle;
  RGB and all6 heat/Gram/color/base/filter adjoints pass existing tolerances.
  Zero-response RGB matches; no zero-response gradient claim.
- Source counts1,17,8193 and an empty view match direct cdist; no4096-source cap.
- Graph retry and full overflow fallback match ordered CSR/source-major support
  exactly (4854 pairs via GPU retry;6809 via tensor fallback).
-64 inherited-loop updates from a trained checkpoint passed finite-state and
  original optimizer bindings. Its11.58s includes first-call setup and is not
  a steady timing claim or resumed optimizer state.
-77 HKS/script modules parse; CLI previews propagate the option to all4 workers
  without starting a GPU. The actual four-worker workflow then completed.
-89 native source files unchanged versus before-task hashes. All169 completed-run
  source hashes match the validated archive. Only comments/docstrings changed
  in2 Python files after the full run; executable AST is identical.

A first FAISS-based selector failed compact consistency and was rejected without
relaxing checks. Repeated identical source/query embeddings yielded different
cutoff candidates in5/256 rows. Failed gates/snapshots are retained with
`faiss_failed_` prefixes. The successful version uses float64 matrix selection.
Two synthetic harness attempts failed before verification (missing device tile
argument; insufficient dispatch budget); corrected tests passed. An initial
framework import stalled and only that diagnostic process was interrupted.
All commands, failures and corrected checks are preserved in
`diagnostic_commands.json`, `gpu.log` and the individual JSON records.

Cold native verification imports took176s in this allocation; source/archive
provenance also costs time. These waits are retained in worker/process totals,
not counted as GPU computation. Later native training startup recorded6.64s
imports,21.83s trainer/assets,44.01s provenance. The previous native run's initial
model receipt differs from this fresh pair, while RNG/sampler/evaluation match;
therefore earlier graph results are historical context, not an isolated ablation.

## Changed implementation files

- `hktex_splatting/knn_heat/triangle_kernel_support.py`
- `hktex_splatting/modules/spectral_heat_field.py`
- `hktex_splatting/rendering/device_camera.py`
- `hktex_splatting/rendering/heat_kernel_splatting.py`
- `hktex_splatting/training/surface_adapter.py`
- `hktex_splatting/training/training_checks.py`
- `hktex_splatting/triton/heat_kernel_splatting.py`
- `splatting_script/experiments/train_surface.py`

Documentation updated: `hktex_splatting/README.md`,
`docs/HEAT_KERNEL_SPLATTING_ARCHITECTURE.md`, `docs/HKS_WORK_LOG.md`.
No dependencies, meshes, eigensystems, camera files, original code or research
results were deleted. All pre-existing staged/unstaged changes were retained;
no staging, reset, stash, commit or push.

Recovery: inspect an individual pre-edit source with
`tar -xOf experiments/hks_accuracy_20261123/before_sources.tar.gz PATH`.
Exact full-run code is in `validated_sources.tar.gz`; final changes against the
pre-edit snapshot are in `implementation.diff`. Avoid resetting the dirty tree.

## Running and limitations

Add **`--support-domain spectral`** to the previous all-mesh training loop; use
new output directories. Fresh initialization/training is needed to assess this
policy; loading old graph-trained parameters does not undo their training bias.
Other meshes, resolutions, seeds and non-A100 float64 performance remain to be
validated. Coarse triangles can enlarge the pair union and memory requirements;
existing record/byte guards still reject unsafe sizes. No universal quality win,
full native pixel identity or5× training speedup has been established.
