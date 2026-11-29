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
| hybrid_verify | complete |
| hybrid_train | complete |

**Boundary-stop experiment:** `avoid_holes=false` differs from the original default boundary policy. The table records the actual setting for each backend.


| Metric | Original HKTex | HKS camera pixels |
|---|---:|---:|
| Completed updates | N/A | 601 |
| Final kernel count | N/A | 1188 |
| Original optimise call seconds (includes setup/verification/plots) | N/A | 80.26902202199562 |
| Training interval seconds (see scope) | N/A | 24.724514407018432 |
| Complete process wall seconds | N/A | 132.33746303600492 |
| Worker body seconds (excludes interpreter entry/initial source scan) | N/A | 128.47699192000437 |
| Last sampled-batch loss | N/A | 0.0135966120287776 |
| Held-out deployed camera PSNR dB | N/A | 18.015508497517324 |
| Held-out common native-field PSNR dB | N/A | 17.919132455415443 |
| Peak allocated PyTorch bytes | N/A | 2360656896 |
| Peak reserved PyTorch bytes | N/A | 9743368192 |
| Geodesic warning calls | N/A | 0 |
| Geodesic failed-sample events | N/A | 0 |
| Tracer avoid_holes (false = boundary stop) | N/A | False |

## hybrid

Held-out camera quality: `{"native_field": {"mse": 0.016146810725331306, "psnr_db": 17.919132455415443, "exact_match": false}, "trained_backend": {"mse": 0.01579243689775467, "psnr_db": 18.015508497517324, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 2360656896, "reserved_bytes": 9743368192}`.
Density count-change steps (zero-based): `[400, 600]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 710, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `205527616`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 601, "raster_seconds": 0.6680533145263325, "target_seconds": 0.577099079178879, "raster_calls": 601, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `{"visible_pixels": 710, "visible_triangles": 710, "pixels_per_triangle": 1.0, "screen_tiles": 64, "scope": "Most recent HKS camera frame; not a whole-run average"}` / `{"backend": "resident", "dynamic_topology_policy": "fresh_each_forward", "dynamic_cache_hits": 0, "support_id_d2h_bytes": 0, "dynamic_h2d_bytes": 0, "explicit_d2h_calls": 1, "transfer_bytes": 32, "allocation_metadata_bytes": 32, "allocation_syncs": 1, "candidate_chunks": 6, "retained_pairs": 47324, "geometry_reused": false, "dispatch_reused": false, "coefficient_topology_reused": false, "metadata_backend": "triton_block_scan", "support_selector": "fused", "fused_chunks": 2, "source_count": 1100, "distance_layout": "source8", "row_radix_fallback": null, "pruning_requested": "none", "pruning_used": false, "pruning_unused_reason": null, "selector_fallback": null, "native_distance_fallback": null, "native_topk_fallback": null, "selection_algorithm": "row_sort", "selection_tie_policy": "native_single_block", "source_tile_size": null}`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 25.385617897991324 |
| seed_and_mesh_data_setup | 0.5718142359983176 |
| sampler_cache_setup | 2.251011043001199 |
| trainer_model_and_spectral_setup | 4.132814131007763 |
| controls_provenance_and_final_gpu_wait | 4.338416779995896 |
| Original-loop setup before initial receipt | 12.983097445976455 |
| Initial receipt and RGB/VJP gates | 42.56134138800553 |

The original loop is inherited. Original optimization policies are the default; custom HKS policies are explicitly labeled when selected. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and original plots when enabled. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
