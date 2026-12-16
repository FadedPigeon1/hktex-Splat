# Original HKTex versus HKS: rasterized camera training

Rasterized camera pixels for both; visibility policy fresh; real screen tiles; no importance pool. Inherited original optimisation loop; native density/optimizers stay original. Requested HKS policies are recorded explicitly. Adaptive sampling and density decisions may diverge after learning diverges. No speedup claim is inferred from these experimental full-training records.

HKS fixed sampling-probability cache: `False`; training plots: `False`.

Conservative support pruning requested: `none` (eligible shapes only).

Corner coefficient execution: `parallel`.

Tiled selector merge: `row-topk`.

Surface adapter: `direct`.

**Explicit shared camera initialization:** native initial positions/face IDs and associated residual/mean colors are copied before any update. All other model fields, RNG, evaluation and fixed assets must match. Rejected proposals are retained.

**Custom HKS training experiment:** native uses original policies; HKS uses requested density/optimizer policies. This does not isolate renderer speed.
Requested HKS density: `hks`; optimizer: `original`.

Triangle rasterization backend: `nvdiffrast`; fresh GPU mode retains visibility on device for HKS. Actual camera tiles, image-space texture loss, adaptive density and original-loop optimization. Unlit RGB; held-out quality uses heldout_left.

Visibility: `fresh`; shared target sampling: `gpu`. GPU target times measure host work/enqueue; synchronized whole-run times include completion.

**DIAGNOSTIC / UNVALIDATED:** bounded render variation is allowed. Strict failures and diagnostic acceptance remain recorded. No validated performance or numerical-equivalence claim.

**Experimental adapter:** raw training/quality measurements only; no validated speedup claim. Full checkpoints and manifests are retained for verification.

| Job | Status |
|---|---|
| native_verify | complete |
| hybrid_verify | complete |
| native_train | complete |
| hybrid_train | complete |

**Boundary-stop experiment:** `avoid_holes=false` differs from the original default boundary policy. The table records the actual setting for each backend.


| Metric | Original HKTex | HKS camera pixels |
|---|---:|---:|
| Completed updates | 5000 | 5000 |
| Final kernel count | 5000 | 4262 |
| Original optimise call seconds (includes setup/verification/plots) | 200.01688666641712 | 246.0324037000537 |
| Training interval seconds (see scope) | 148.48335766419768 | 184.48287972435355 |
| Complete process wall seconds | 249.26654190011322 | 295.2788752131164 |
| Worker body seconds (excludes interpreter entry/initial source scan) | 245.0921299252659 | 291.49604336358607 |
| Last sampled-batch loss | 0.011429276317358017 | 0.016882268711924553 |
| Held-out deployed camera PSNR dB | 21.675861419775924 | 20.727640421450545 |
| Held-out common native-field PSNR dB | 21.675861419775924 | 20.55932706254228 |
| Peak allocated PyTorch bytes | 13286284288 | 2557548544 |
| Peak reserved PyTorch bytes | 16728981504 | 9831448576 |
| Geodesic warning calls | 0 | 0 |
| Geodesic failed-sample events | 0 | 0 |
| Tracer avoid_holes (false = boundary stop) | False | False |

Matched controls and initial model/RNG/pool/held-out receipts: True.
Identical camera metadata trajectory (not pixel content): True.

## native

Held-out camera quality: `{"native_field": {"mse": 0.00679851183667779, "psnr_db": 21.675861419775924, "exact_match": false}, "trained_backend": {"mse": 0.00679851183667779, "psnr_db": 21.675861419775924, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 13286284288, "reserved_bytes": 16728981504}`.
Density count-change steps (zero-based): `[400, 500, 600, 700, 800]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 1024, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `205527616`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 5000, "raster_seconds": 4.83144092746079, "target_seconds": 3.7862406242638826, "raster_calls": 5000, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `null` / `null`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 22.444671045988798 |
| seed_and_mesh_data_setup | 0.5878590159118176 |
| sampler_cache_setup | 2.624639106914401 |
| trainer_model_and_spectral_setup | 4.114882968366146 |
| controls_provenance_and_final_gpu_wait | 4.673923812806606 |
| Original-loop setup before initial receipt | 14.162874981760979 |
| Initial receipt and RGB/VJP gates | 37.37059444561601 |

## hybrid

Held-out camera quality: `{"native_field": {"mse": 0.008791587315499783, "psnr_db": 20.55932706254228, "exact_match": false}, "trained_backend": {"mse": 0.008457382209599018, "psnr_db": 20.727640421450545, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 2557548544, "reserved_bytes": 9831448576}`.
Density count-change steps (zero-based): `[400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400, 2600, 2800, 3000, 3200, 3400]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 1024, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `205527616`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 5000, "raster_seconds": 4.881904253736138, "target_seconds": 3.7908076625317335, "raster_calls": 5000, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `{"visible_pixels": 15256, "visible_triangles": 4288, "pixels_per_triangle": 3.5578358208955225, "screen_tiles": 256, "scope": "Most recent HKS camera frame; not a whole-run average"}` / `{"backend": "resident", "dynamic_topology_policy": "fresh_each_forward", "dynamic_cache_hits": 0, "support_id_d2h_bytes": 0, "dynamic_h2d_bytes": 0, "explicit_d2h_calls": 1, "transfer_bytes": 32, "allocation_metadata_bytes": 32, "allocation_syncs": 1, "candidate_chunks": 34, "retained_pairs": 319627, "geometry_reused": false, "dispatch_reused": false, "coefficient_topology_reused": false, "metadata_backend": "triton_block_scan", "support_selector": "fused", "fused_chunks": 9, "source_count": 4262, "distance_layout": "face4_source16", "row_radix_fallback": null, "pruning_requested": "none", "pruning_used": false, "pruning_unused_reason": null, "selector_fallback": null, "native_distance_fallback": null, "native_topk_fallback": null, "selection_algorithm": "row_topk", "selection_tie_policy": "distance_then_source_id", "source_tile_size": null}`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 22.312691716477275 |
| seed_and_mesh_data_setup | 0.610264215618372 |
| sampler_cache_setup | 2.068509867414832 |
| trainer_model_and_spectral_setup | 4.178686801344156 |
| controls_provenance_and_final_gpu_wait | 4.575740002095699 |
| Original-loop setup before initial receipt | 13.696914022788405 |
| Initial receipt and RGB/VJP gates | 47.852564653381705 |

The original loop is inherited. Original optimization policies are the default; custom HKS policies are explicitly labeled when selected. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and original plots when enabled. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
