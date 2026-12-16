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
| Final kernel count | 5000 | 4169 |
| Original optimise call seconds (includes setup/verification/plots) | 145.78804078599205 | 205.35449217399582 |
| Training interval seconds (see scope) | 101.0843197980139 | 147.47167345200432 |
| Complete process wall seconds | 195.2692512590147 | 245.40447445900645 |
| Worker body seconds (excludes interpreter entry/initial source scan) | 191.18977966098464 | 241.50695688999258 |
| Last sampled-batch loss | 0.007241292390972376 | 0.017600776627659798 |
| Held-out deployed camera PSNR dB | 18.951991576026206 | 19.183796243973767 |
| Held-out common native-field PSNR dB | 18.950001337363872 | 19.111232385899648 |
| Peak allocated PyTorch bytes | 5061141504 | 2487878144 |
| Peak reserved PyTorch bytes | 9695133696 | 9808379904 |
| Geodesic warning calls | 0 | 0 |
| Geodesic failed-sample events | 0 | 0 |
| Tracer avoid_holes (false = boundary stop) | False | False |

Matched controls and initial model/RNG/pool/held-out receipts: True.
Identical camera metadata trajectory (not pixel content): True.

## native

Held-out camera quality: `{"native_field": {"mse": 0.012735026888549328, "psnr_db": 18.950001337363872, "exact_match": false}, "trained_backend": {"mse": 0.012729192152619362, "psnr_db": 18.951991576026206, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 5061141504, "reserved_bytes": 9695133696}`.
Density count-change steps (zero-based): `[400, 500, 600, 700, 800, 900]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 710, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `205527616`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 5000, "raster_seconds": 4.501874062727438, "target_seconds": 3.660183493688237, "raster_calls": 5000, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `null` / `null`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 25.739913275989238 |
| seed_and_mesh_data_setup | 0.6225284780084621 |
| sampler_cache_setup | 2.484323588985717 |
| trainer_model_and_spectral_setup | 4.177093892998528 |
| controls_provenance_and_final_gpu_wait | 4.330629542004317 |
| Original-loop setup before initial receipt | 12.964283095992869 |
| Initial receipt and RGB/VJP gates | 31.739405108004576 |

## hybrid

Held-out camera quality: `{"native_field": {"mse": 0.012270909734070301, "psnr_db": 19.111232385899648, "exact_match": false}, "trained_backend": {"mse": 0.012067585252225399, "psnr_db": 19.183796243973767, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 2487878144, "reserved_bytes": 9808379904}`.
Density count-change steps (zero-based): `[400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400, 2600, 2800, 3000, 3200, 3400]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 710, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `205527616`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 5000, "raster_seconds": 4.796110390278045, "target_seconds": 3.951515081105754, "raster_calls": 5000, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `{"visible_pixels": 3819, "visible_triangles": 2755, "pixels_per_triangle": 1.3862068965517242, "screen_tiles": 64, "scope": "Most recent HKS camera frame; not a whole-run average"}` / `{"backend": "resident", "dynamic_topology_policy": "fresh_each_forward", "dynamic_cache_hits": 0, "support_id_d2h_bytes": 0, "dynamic_h2d_bytes": 0, "explicit_d2h_calls": 1, "transfer_bytes": 32, "allocation_metadata_bytes": 32, "allocation_syncs": 1, "candidate_chunks": 22, "retained_pairs": 201809, "geometry_reused": false, "dispatch_reused": false, "coefficient_topology_reused": false, "metadata_backend": "triton_block_scan", "support_selector": "fused", "fused_chunks": 6, "source_count": 4169, "distance_layout": "face4_source16", "row_radix_fallback": null, "pruning_requested": "none", "pruning_used": false, "pruning_unused_reason": null, "selector_fallback": null, "native_distance_fallback": null, "native_topk_fallback": null, "selection_algorithm": "row_topk", "selection_tie_policy": "distance_then_source_id", "source_tile_size": null}`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 13.968127608997747 |
| seed_and_mesh_data_setup | 0.5680592650023755 |
| sampler_cache_setup | 2.1637552609900013 |
| trainer_model_and_spectral_setup | 3.756690451002214 |
| controls_provenance_and_final_gpu_wait | 4.325544871011516 |
| Original-loop setup before initial receipt | 13.301792432001093 |
| Initial receipt and RGB/VJP gates | 44.58097761700628 |

The original loop is inherited. Original optimization policies are the default; custom HKS policies are explicitly labeled when selected. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and original plots when enabled. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
