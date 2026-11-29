# Original HKTex versus HKS: rasterized camera training

Rasterized camera pixels for both; visibility policy fresh; real screen tiles; no importance pool. Inherited original optimisation loop; native density/optimizers stay original. Requested HKS policies are recorded explicitly. Adaptive sampling and density decisions may diverge after learning diverges. No speedup claim is inferred from these experimental full-training records.

**Stage profiling enabled: diagnostic timings include synchronization overhead.**

HKS fixed sampling-probability cache: `False`; training plots: `False`.

Conservative support pruning requested: `prefix` (eligible shapes only).

Corner coefficient execution: `parallel`.

Tiled selector merge: `row-topk`.

Surface adapter: `direct`.

**Explicit shared camera initialization:** native initial positions/face IDs and associated residual/mean colors are copied before any update. All other model fields, RNG, evaluation and fixed assets must match. Rejected proposals are retained.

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
| Completed updates | N/A | 40 |
| Final kernel count | N/A | 5000 |
| Original optimise call seconds (includes setup/verification/plots) | N/A | 67.693175168999 |
| Training interval seconds (see scope) | N/A | 4.639994438999565 |
| Complete process wall seconds | N/A | 116.64426131700748 |
| Worker body seconds (excludes interpreter entry/initial source scan) | N/A | 112.97131511199404 |
| Last sampled-batch loss | N/A | 0.02672654576599598 |
| Held-out deployed camera PSNR dB | N/A | 19.506587919224465 |
| Held-out common native-field PSNR dB | N/A | 19.447124385305614 |
| Peak allocated PyTorch bytes | N/A | 2431639040 |
| Peak reserved PyTorch bytes | N/A | 12173967360 |
| Geodesic warning calls | N/A | 0 |
| Geodesic failed-sample events | N/A | 0 |
| Tracer avoid_holes (false = boundary stop) | N/A | False |

## hybrid

Held-out camera quality: `{"native_field": {"mse": 0.01135762594640255, "psnr_db": 19.447124385305614, "exact_match": false}, "trained_backend": {"mse": 0.011203177273273468, "psnr_db": 19.506587919224465, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 2431639040, "reserved_bytes": 12173967360}`.
Density count-change steps (zero-based): `[]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 710, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `205527616`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 40, "raster_seconds": 0.042167344101471826, "target_seconds": 0.03358482292969711, "raster_calls": 40, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `{"visible_pixels": 3819, "visible_triangles": 2755, "pixels_per_triangle": 1.3862068965517242, "screen_tiles": 64, "scope": "Most recent HKS camera frame; not a whole-run average"}` / `{"backend": "resident", "dynamic_topology_policy": "fresh_each_forward", "dynamic_cache_hits": 0, "support_id_d2h_bytes": 0, "dynamic_h2d_bytes": 0, "explicit_d2h_calls": 1, "transfer_bytes": 32, "allocation_metadata_bytes": 32, "allocation_syncs": 1, "candidate_chunks": 22, "retained_pairs": 240031, "geometry_reused": false, "dispatch_reused": false, "coefficient_topology_reused": false, "metadata_backend": "triton_block_scan", "support_selector": "fused", "fused_chunks": 6, "source_count": 5000, "distance_layout": "face4_source16", "row_radix_fallback": null, "pruning_requested": "prefix", "pruning_used": true, "pruning_unused_reason": null, "selector_fallback": null, "native_distance_fallback": null, "native_topk_fallback": null, "selection_algorithm": "row_topk", "selection_tie_policy": "distance_then_source_id", "source_tile_size": null}`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 23.80835590598872 |
| seed_and_mesh_data_setup | 0.6158809790213127 |
| sampler_cache_setup | 2.5963016979803797 |
| trainer_model_and_spectral_setup | 5.165975170006277 |
| controls_provenance_and_final_gpu_wait | 4.379339391016401 |
| Original-loop setup before initial receipt | 13.447580912994454 |
| Initial receipt and RGB/VJP gates | 49.60555882300832 |

Synchronized inclusive wall times; nested stages overlap. Do not sum rows. First prepare_knn receipt/setup is excluded. Sampling and scheduler calls are not separately timed. Diagnostic overhead is included in whole-run times; use a separate unprofiled run for performance.

| Stage | Calls | Inclusive wall seconds |
|---|---:|---:|
| camera_rasterization | 8 | 0.011458126915385947 |
| camera_target_lookup | 8 | 0.004986560990801081 |
| prepare_knn | 8 | 0.003477442980511114 |
| prepare_batch | 8 | 0.0005286559171508998 |
| sample_geometry | 8 | 0.012270334031200036 |
| renderer_preparation | 8 | 0.004363924061181024 |
| spectral::source_state | 8 | 0.010245960962492973 |
| selector::row_distance | 24 | 0.015691861044615507 |
| selector::row_cutoffs_and_output | 24 | 0.012757382995914668 |
| selector::candidate_selection_float64 | 8 | 0.029860862996429205 |
| selector::count_and_scan | 8 | 0.0008960029226727784 |
| selector::allocation_metadata_read | 8 | 0.0003311400068923831 |
| selector::compact_csr | 8 | 0.00048134996904991567 |
| support::triangle_support | 8 | 0.03243188600754365 |
| spectral::triangle_coefficients | 8 | 0.008712738053873181 |
| support::kernel_triangle_tile_queue | 8 | 0.008324599039042369 |
| support::splat_forward | 8 | 0.003362463932717219 |
| support::training_contributions | 8 | 0.0012500760203693062 |
| forward_knn | 8 | 0.08566378999967128 |
| compute_loss | 8 | 0.0007714629755355418 |
| density/0/pre_backward_step | 8 | 0.0015349170134868473 |
| density/1/pre_backward_step | 8 | 0.0013619029778055847 |
| backward | 8 | 0.020033438981045038 |
| density/0/post_backward_step | 8 | 0.0003758200036827475 |
| density/1/post_backward_step | 8 | 0.0002502790011931211 |
| optimizer/0 | 8 | 0.007155835017329082 |
| optimizer/1 | 8 | 0.009231681004166603 |
| reset_knn | 8 | 0.004846448020543903 |

Sample/triangle reuse: `[{"step": 8, "samples": 710, "unique_triangles": 710, "singleton_triangles": 710, "samples_per_triangle": 1.0}, {"step": 9, "samples": 933, "unique_triangles": 932, "singleton_triangles": 931, "samples_per_triangle": 1.0010729613733906}, {"step": 10, "samples": 570, "unique_triangles": 570, "singleton_triangles": 570, "samples_per_triangle": 1.0}, {"step": 11, "samples": 3819, "unique_triangles": 2755, "singleton_triangles": 1914, "samples_per_triangle": 1.3862068965517242}, {"step": 12, "samples": 710, "unique_triangles": 710, "singleton_triangles": 710, "samples_per_triangle": 1.0}, {"step": 13, "samples": 933, "unique_triangles": 932, "singleton_triangles": 931, "samples_per_triangle": 1.0010729613733906}, {"step": 14, "samples": 570, "unique_triangles": 570, "singleton_triangles": 570, "samples_per_triangle": 1.0}, {"step": 15, "samples": 3819, "unique_triangles": 2755, "singleton_triangles": 1914, "samples_per_triangle": 1.3862068965517242}]`.

The original loop is inherited. Original optimization policies are the default; custom HKS policies are explicitly labeled when selected. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and original plots when enabled. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
