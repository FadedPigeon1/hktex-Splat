# Targeted HKS support optimization — 2026-11-23

## Result and scope

Implemented per-source GPU breadth-first graph traversal in the two existing
modules `hktex_splatting/triton/resident_gpu.py` and
`hktex_splatting/knn_heat/triangle_kernel_support.py`. No module was added or
deleted. Current hop count, source-major diagnostic support, face/source CSR
ordering, visibility intersection, spectral equations, top-30 reconstruction,
backward kernels, optimizers and density policies are preserved.

One GPU program owns each source's hash table and queue. Mesh adjacency stays
fixed, but traversal uses current source faces every forward, including invisible
intermediate triangles. The 1,024-entry queue is bounded scratch, not a source
count limit. Scratch-budget failure or row overflow invokes the complete old
tensor traversal. Existing fixed-hop lookup remains preferred when available.
Scratch queue/hash/flags total approximately 58.6 MiB at 5,000 sources, plus
existing support/dispatch allocations. Existing budgets and explicit errors remain.

## Measurements

Scene: trained punga chips, 384,256 triangles, 5,000 kernels, 128², A100 40 GiB,
existing 16-hop support. Same in-memory parameters and camera sequence for A/B.

| Measurement | Old HKS | New HKS | Scope |
|---|---:|---:|---|
| Fresh raster + targets + forward + loss + VJP, median ms | 23.802 | 11.029 | Unprofiled, 20 observations |
| Reversed-order trial, median ms | 23.240 | 11.262 | Unprofiled, 20 observations |
| Support discovery, ms | 16.363 | 0.524 | Instrumented, inclusive stage |
| Visibility intersection, ms | 0.809 | 0.445 | Instrumented, nested in support |
| Entire support stage, ms | 17.317 | 1.664 | Inclusive; do not add child timings |

The unprofiled measured pipeline gain is 2.06–2.16× against previous HKS.
Raw observations, including outliers, remain in `pipeline_ab.json`.
Instrumented source-state preparation was about 0.90 ms before this change:
the historical 14.17 ms source-state measurement is not this bottleneck.
The optimized profile has a 29.38 ms geometry outlier; it is not a reliable
whole-step estimate. Profile stages overlap and must not be summed.

Eight warmed 64-update trials also executed the inherited original training loop
with fresh original optimizers/schedulers, camera supervision and source-face
movement. New times: 0.854–0.920 s; old: 1.582–3.485 s. The wide old variation
precludes a precise optimizer-inclusive speedup claim. These trials start at the
trained checkpoint and reset iteration numbering; density intervals are inactive,
so they do not validate a complete densification cycle or resumed optimizer state.
All camera hashes match and losses are finite. Final learned parameters differ
beyond frozen VJP tolerances both between old/new and between repeats of the same
implementation (`short_training_drift.json`). Nondeterminism is a possible cause,
not an established explanation. Long-trajectory equivalence remains unproven.

No new 5,000-update native-versus-HKS comparison, held-out PSNR or peak-memory
comparison was run. Do not infer a 5× full-training result from these numbers.
The existing completed chips/skull native comparisons remain historical results.

## Correctness actually executed on GPU

- 49 graph cases against independent CPU BFS, including hops 0–32, disconnected
  cases, duplicate seeds, self loops, hash collisions and intentional overflow.
- Four real camera views: ordered CSR, corner heat, Gram matrices, top IDs,
  weights and final RGB bit exact against pre-edit HKS; all seven parameter VJPs
  pass unchanged tolerances (atol 3e-5, rtol 3e-4).
- Eight batches of 5,000 random source faces on the actual chips graph: ordered
  visible CSR and discovered-pair totals exactly match the old traversal.
- End-to-end overflow fallback: 48-hop grid support, 4,854 discovered pairs;
  fallback flag `row_overflow`, all CSR/source-major arrays exactly match the
  reference traversal. No truncated support published.

Raw records: `graph_units.json`, `trained_gates.json`, `moving_source_gate.json`,
`fallback_gate.json`, `baseline_profile.json`, `optimized_profile.json`.

## Quality finding and remaining work

On 256 identical surface samples using frozen HKS-trained chips parameters,
16-hop support contains 19.79% of native positive top-30 kernel IDs and 25.02%
of their total native weight. Mean candidates: 7.10; 98.83% of these pixels have
fewer than 30 candidates. This is evidence of support mismatch on this sampled
view, not a quantified explanation of the entire PSNR gap. The new traversal
preserves this same approximation. It does not solve native-field quality or
training-trajectory differences. Coverage/quality across views and a fresh full
paired training run remain necessary before making a native speed/quality claim.
Skull full rendering and active density events were not validated in this sweep.

## Harness costs and exclusions

An initial production-worker setup spent about eight minutes hashing the 9 GB
spectral archive for provenance; only our diagnostic Python was interrupted.
Production hashing/validation was not edited or loosened. The already constructed
trainer was reused for the independent in-memory checks above. Therefore the
`setup/` directory is NOT a completed production preflight receipt.

Early `old_updates_*`/`new_updates_*` trials restored fixed-mesh buffers, bumped
their tensor versions and forced expensive adjacency reconstruction inside timing.
Those 24–42 s intervals are invalid for steady updates and excluded; one old trial
was interrupted in SciPy adjacency preprocessing. The corrected restore skips
fixed geometry; all failed trials/tracebacks are retained in `gpu.log`.
First-call GeoOpt/JIT and remaining timing variation are retained, not erased.

## Source safety and recovery

Before edits, 176 source/config files were hashed and archived in
`before_manifest.json` and `before_sources.tar.gz`. All 89 original `hktex/`
files are unchanged versus that snapshot. Only the two implementation modules
above changed in that manifest. All 77 HKS/script Python modules parse under
Python 3.11. The system Python 3.6 parser rejects existing modern syntax;
that first check was repeated successfully in the repository's Python 3.11 env.
No standalone testing infrastructure, dependency, CLI or asset was added/removed.
Documentation changed: HKS README and `docs/HKS_WORK_LOG.md`, plus this result.
Per-file pre/post diffs are saved alongside these measurements.

The worktree already contained staged/unstaged/untracked research changes.
Those were retained; global Git status is not this task's diff. No staging,
reset, stash, commit or push. Recover an individual pre-edit source with
`tar -xOf experiments/hks_targeted_20261123/before_sources.tar.gz PATH` to inspect
its exact previous content before choosing a restoration; avoid Git reset.

Only diagnostic Slurm step 20664166.2 was stopped after these checks. Allocation
20664166 and the user's interactive shell were preserved; no new allocation
was requested. No long training run was launched.
