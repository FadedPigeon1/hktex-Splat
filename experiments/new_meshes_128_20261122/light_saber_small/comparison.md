# Original HKTex versus HKS: rasterized camera training

Rasterized camera pixels for both; visibility policy fresh; real screen tiles; no importance pool. Inherited original optimisation loop; native density/optimizers stay original. Requested HKS policies are recorded explicitly. Adaptive sampling and density decisions may diverge after learning diverges. No speedup claim is inferred from these experimental full-training records.

HKS fixed sampling-probability cache: `False`; training plots: `False`.

Conservative support pruning requested: `none` (eligible shapes only).

Corner coefficient execution: `parallel`.

Persistent candidate index: `none`; live coefficients are recomputed.

**Approximation experiment:** strict GPU/eager operator checks remain required. Initial target PSNR may be up to 0.5 dB below native. Final quality and speed are unvalidated until measured.

**Approximate kernel-centric HKS:** source-seeded edge-hop support, 16 hops; strict native-field validation required.

Association: kernel-seeded mesh-edge graph; legacy selector-merge setting is inactive.

Surface adapter: `direct`.

**Explicit shared camera initialization:** native initial positions/face IDs and associated residual/mean colors are copied before any update. All other model fields, RNG, evaluation and fixed assets must match. Rejected proposals are retained.

**Analytic lighting, not ray tracing:** both fields reconstruct sRGB material albedo, then share Lambert/GGX shading in linear radiance, including lit targets and timed forwards. Known light, fixed face normals, roughness/F0; no shadows, indirect light or inverse-light estimation. PSNR reference peak is 1 even when radiance exceeds 1. Do not compare these timings/PSNR with unlit or Mitsuba results.
Light/material controls: `{"ambient": 0.1, "backend": "auto", "direction": [0.3, 0.8, 0.6], "intensity": 3.0, "mode": "ggx", "roughness": 0.112565, "specular": 0.04}`.

Triangle rasterization backend: `nvdiffrast`; fresh GPU mode retains visibility on device for HKS. Actual camera tiles, adaptive density and original-loop optimization. Lighting: `ggx`; final quality aggregates recorded held-out views, while initial checks and forward latency use the saved first view.

Visibility: `fresh`; shared target sampling: `gpu`. GPU target times measure host work/enqueue; synchronized whole-run times include completion.

**Experimental adapter:** raw training/quality measurements only; no validated speedup claim. Full checkpoints and manifests are retained for verification.

| Job | Status |
|---|---|
| native_verify | complete |
| hybrid_verify | complete |
| native_train | failed |
| hybrid_train | skipped_after_failure |

Validation diagnostics for hybrid_verify (not performance measurements):
GPU/eager implementation checks: `True`; native-field equivalence: `False`.
Approximation accepted: `True`; initial PSNR drop dB: `0.4561056474209375`.
Graph support missing native selected weight fraction: `0.06458696722984314`.
Native-candidate replay: {"samples": 309, "candidate_ids_equal": true, "native_response_max_abs": 1.2352259159088135, "native_rgb_max_abs": 0.8463329672813416, "native_top_ids_equal": false, "operator_rgb_max_abs": 7.450580596923828e-09, "operator_contributions": {"ordered_ids_equal": true, "membership_equal": true, "weights_by_source_close": true, "padding_valid": true, "rows_with_different_membership": 0, "max_weight_error_same_membership": 0.0, "passed": true}, "operator_passed": true}.
Replay/native parameter VJPs all close: `False`.

Final PSNR uses foreground-sample-weighted MSE across heldout_left, heldout_right. Per-view scores remain in result.json; initial gates and forward latency use the saved first view.

| Metric | Original HKTex | Kernel-centric HKS camera pixels |
|---|---:|---:|
| Completed updates | N/A | N/A |
| Final kernel count | N/A | N/A |
| Original optimise call seconds (includes setup/verification/plots) | N/A | N/A |
| Training interval seconds (see scope) | N/A | N/A |
| Forward-only median seconds (fixed input visibility) | N/A | N/A |
| Complete process wall seconds | N/A | N/A |
| Worker body seconds (excludes interpreter entry/initial source scan) | N/A | N/A |
| Last sampled-batch loss | N/A | N/A |
| Held-out deployed camera PSNR dB | N/A | N/A |
| Held-out common native-field PSNR dB | N/A | N/A |
| Peak allocated PyTorch bytes | N/A | N/A |
| Peak reserved PyTorch bytes | N/A | N/A |
| Geodesic warning calls | N/A | N/A |
| Geodesic failed-sample events | N/A | N/A |
| Tracer avoid_holes (false = boundary stop) | N/A | N/A |

The original loop is inherited. Original optimization policies are the default; custom HKS policies are explicitly labeled when selected. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and original plots when enabled. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
