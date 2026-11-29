# Original HKTex versus HKS: rasterized camera training

Rasterized camera pixels for both; visibility policy fresh; real screen tiles; no importance pool. Inherited original optimisation loop; native density/optimizers stay original. Requested HKS policies are recorded explicitly. Adaptive sampling and density decisions may diverge after learning diverges. No speedup claim is inferred from these experimental full-training records.

HKS fixed sampling-probability cache: `False`; training plots: `False`.

Conservative support pruning requested: `prefix` (eligible shapes only).

Tiled selector merge: `row-radix`.

Surface adapter: `direct`.

**Explicit shared camera initialization:** native initial positions/face IDs and associated residual/mean colors are copied before any update. All other model fields, RNG, evaluation and fixed assets must match. Rejected proposals are retained.

Triangle rasterization backend: `nvdiffrast`; fresh GPU mode retains visibility on device for HKS. Actual camera tiles, image-space texture loss, adaptive density and original-loop optimization. Unlit RGB; held-out quality uses heldout_left.

Visibility: `fresh`; shared target sampling: `gpu`. GPU target times measure host work/enqueue; synchronized whole-run times include completion.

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
| Final kernel count | 5000 | 5000 |
| Original optimise call seconds (includes setup/verification/plots) | 127.21285919900401 | 206.7541902209923 |
| Training interval seconds (see scope) | 83.34083703401848 | 143.11845253099455 |
| Complete process wall seconds | 174.77402597499895 | 251.78270266400068 |
| Worker body seconds (excludes interpreter entry/initial source scan) | 171.19253770800424 | 247.44715816600365 |
| Last sampled-batch loss | 0.008567607961595058 | 0.00906177144497633 |
| Held-out deployed camera PSNR dB | 19.9271382200449 | 19.783771022151992 |
| Held-out common native-field PSNR dB | 19.92687174303769 | 19.65622922506803 |
| Peak allocated PyTorch bytes | 5061141504 | 2503942144 |
| Peak reserved PyTorch bytes | 12150898688 | 12205424640 |
| Geodesic warning calls | 0 | 0 |
| Geodesic failed-sample events | 0 | 0 |
| Tracer avoid_holes (false = boundary stop) | False | False |

Matched controls and initial model/RNG/pool/held-out receipts: True.
Identical camera metadata trajectory (not pixel content): True.

## native

Held-out camera quality: `{"native_field": {"mse": 0.010169809684157372, "psnr_db": 19.92687174303769, "exact_match": false}, "trained_backend": {"mse": 0.01016918569803238, "psnr_db": 19.9271382200449, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 5061141504, "reserved_bytes": 12150898688}`.
Density count-change steps (zero-based): `[1000, 1100, 1200]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 710, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `205527616`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 5000, "raster_seconds": 4.97239446718595, "target_seconds": 4.124744439381175, "raster_calls": 5000, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `null` / `null`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 23.63136917501106 |
| seed_and_mesh_data_setup | 0.6271039699786343 |
| sampler_cache_setup | 2.51404870999977 |
| trainer_model_and_spectral_setup | 4.938636605016654 |
| controls_provenance_and_final_gpu_wait | 4.361005107988603 |
| Original-loop setup before initial receipt | 13.256082637002692 |
| Initial receipt and RGB/VJP gates | 30.615907799015986 |

## hybrid

Held-out camera quality: `{"native_field": {"mse": 0.010823733173310757, "psnr_db": 19.65622922506803, "exact_match": false}, "trained_backend": {"mse": 0.010510488413274288, "psnr_db": 19.783771022151992, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 2503942144, "reserved_bytes": 12205424640}`.
Density count-change steps (zero-based): `[1000, 1100, 1200, 1300]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 710, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `205527616`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 5000, "raster_seconds": 5.165815911634127, "target_seconds": 4.58889601539704, "raster_calls": 5000, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `{"visible_pixels": 3819, "visible_triangles": 2755, "pixels_per_triangle": 1.3862068965517242, "screen_tiles": 64, "scope": "Most recent HKS camera frame; not a whole-run average"}` / `{"backend": "resident", "dynamic_topology_policy": "fresh_each_forward", "dynamic_cache_hits": 0, "support_id_d2h_bytes": 0, "dynamic_h2d_bytes": 0, "explicit_d2h_calls": 1, "transfer_bytes": 32, "allocation_metadata_bytes": 32, "allocation_syncs": 1, "candidate_chunks": 22, "retained_pairs": 289224, "geometry_reused": false, "dispatch_reused": false, "coefficient_topology_reused": false, "metadata_backend": "triton_block_scan", "support_selector": "fused", "fused_chunks": 6, "source_count": 5000, "distance_layout": "face4_source16", "row_radix_fallback": null, "pruning_requested": "prefix", "pruning_used": true, "pruning_unused_reason": null, "selector_fallback": null, "native_distance_fallback": null, "native_topk_fallback": null, "selection_algorithm": "row_radix", "selection_tie_policy": "distance_then_source_id", "source_tile_size": null}`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 17.542186145001324 |
| seed_and_mesh_data_setup | 0.585810243996093 |
| sampler_cache_setup | 1.9708837610087357 |
| trainer_model_and_spectral_setup | 4.342366814991692 |
| controls_provenance_and_final_gpu_wait | 4.458807071991032 |
| Original-loop setup before initial receipt | 13.202486394991865 |
| Initial receipt and RGB/VJP gates | 50.43319507400156 |

The original loop is inherited. Original optimization policies are the default; custom HKS policies are explicitly labeled when selected. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and original plots when enabled. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
