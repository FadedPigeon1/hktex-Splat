# Original HKTex versus HKS: rasterized camera training

Rasterized camera pixels for both; visibility policy fresh; real screen tiles; no importance pool. Inherited original optimisation loop; native density/optimizers stay original. Requested HKS policies are recorded explicitly. Adaptive sampling and density decisions may diverge after learning diverges. No speedup claim is inferred from these experimental full-training records.

**Stage profiling enabled: diagnostic timings include synchronization overhead.**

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
| Completed updates | 40 | 40 |
| Final kernel count | 5000 | 5000 |
| Original optimise call seconds (includes setup/verification/plots) | 52.36921221300145 | 76.005163283 |
| Training interval seconds (see scope) | 2.107045675016707 | 4.394571437995182 |
| Complete process wall seconds | 110.67024958698312 | 120.1849474949995 |
| Worker body seconds (excludes interpreter entry/initial source scan) | 105.35708891699323 | 116.27400676297839 |
| Last sampled-batch loss | 0.02595510333776474 | 0.02671715058386326 |
| Held-out deployed camera PSNR dB | 19.548963000468397 | 19.507580142868854 |
| Held-out common native-field PSNR dB | 19.548963000468397 | 19.44315687988979 |
| Peak allocated PyTorch bytes | 5061141504 | 2431639040 |
| Peak reserved PyTorch bytes | 12150898688 | 12173967360 |
| Geodesic warning calls | 0 | 0 |
| Geodesic failed-sample events | 0 | 0 |
| Tracer avoid_holes (false = boundary stop) | False | False |

Matched controls and initial model/RNG/pool/held-out receipts: True.
Identical camera metadata trajectory (not pixel content): True.

## native

Held-out camera quality: `{"native_field": {"mse": 0.011094396933913231, "psnr_db": 19.548963000468397, "exact_match": false}, "trained_backend": {"mse": 0.011094396933913231, "psnr_db": 19.548963000468397, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 5061141504, "reserved_bytes": 12150898688}`.
Density count-change steps (zero-based): `[]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 710, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `205527616`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 40, "raster_seconds": 0.04073144315043464, "target_seconds": 0.03307593206409365, "raster_calls": 40, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `null` / `null`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 32.53209731398965 |
| seed_and_mesh_data_setup | 0.6152695339987986 |
| sampler_cache_setup | 2.6608889220224228 |
| trainer_model_and_spectral_setup | 4.835841571999481 |
| controls_provenance_and_final_gpu_wait | 4.256167054991238 |
| Original-loop setup before initial receipt | 13.209684214001754 |
| Initial receipt and RGB/VJP gates | 37.05243797399453 |

Synchronized inclusive wall times; nested stages overlap. Do not sum rows. First prepare_knn receipt/setup is excluded. Sampling and scheduler calls are not separately timed. Diagnostic overhead is included in whole-run times; use a separate unprofiled run for performance.

| Stage | Calls | Inclusive wall seconds |
|---|---:|---:|
| camera_rasterization | 8 | 0.01097739694523625 |
| camera_target_lookup | 8 | 0.004907936934614554 |
| prepare_knn | 8 | 0.01264175702817738 |
| prepare_batch | 8 | 0.04934233700623736 |
| forward_knn | 8 | 0.007327976054511964 |
| compute_loss | 8 | 0.0007136849453672767 |
| density/0/pre_backward_step | 8 | 0.0004456390452105552 |
| density/1/pre_backward_step | 8 | 0.00029039799119345844 |
| backward | 8 | 0.03949648997513577 |
| density/0/post_backward_step | 8 | 0.0003838790289591998 |
| density/1/post_backward_step | 8 | 0.00024728404241614044 |
| optimizer/0 | 8 | 0.007046234968584031 |
| optimizer/1 | 8 | 0.008946190995629877 |
| reset_knn | 8 | 0.0040747639432083815 |

Sample/triangle reuse: `[]`.

## hybrid

Held-out camera quality: `{"native_field": {"mse": 0.011368006467819214, "psnr_db": 19.44315687988979, "exact_match": false}, "trained_backend": {"mse": 0.011200617998838425, "psnr_db": 19.507580142868854, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 2431639040, "reserved_bytes": 12173967360}`.
Density count-change steps (zero-based): `[]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 710, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `205527616`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 40, "raster_seconds": 0.041727951989741996, "target_seconds": 0.034436446032486856, "raster_calls": 40, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `{"visible_pixels": 3819, "visible_triangles": 2755, "pixels_per_triangle": 1.3862068965517242, "screen_tiles": 64, "scope": "Most recent HKS camera frame; not a whole-run average"}` / `{"backend": "resident", "dynamic_topology_policy": "fresh_each_forward", "dynamic_cache_hits": 0, "support_id_d2h_bytes": 0, "dynamic_h2d_bytes": 0, "explicit_d2h_calls": 1, "transfer_bytes": 32, "allocation_metadata_bytes": 32, "allocation_syncs": 1, "candidate_chunks": 22, "retained_pairs": 240025, "geometry_reused": false, "dispatch_reused": false, "coefficient_topology_reused": false, "metadata_backend": "triton_block_scan", "support_selector": "fused", "fused_chunks": 6, "source_count": 5000, "distance_layout": "face4_source16", "row_radix_fallback": null, "pruning_requested": "prefix", "pruning_used": true, "pruning_unused_reason": null, "selector_fallback": null, "native_distance_fallback": null, "native_topk_fallback": null, "selection_algorithm": "row_radix", "selection_tie_policy": "distance_then_source_id", "source_tile_size": null}`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 20.281817048991797 |
| seed_and_mesh_data_setup | 0.5687313830130734 |
| sampler_cache_setup | 1.8684229069913272 |
| trainer_model_and_spectral_setup | 4.147570141009055 |
| controls_provenance_and_final_gpu_wait | 4.270266868988983 |
| Original-loop setup before initial receipt | 13.349004843010334 |
| Initial receipt and RGB/VJP gates | 58.26152810599888 |

Synchronized inclusive wall times; nested stages overlap. Do not sum rows. First prepare_knn receipt/setup is excluded. Sampling and scheduler calls are not separately timed. Diagnostic overhead is included in whole-run times; use a separate unprofiled run for performance.

| Stage | Calls | Inclusive wall seconds |
|---|---:|---:|
| camera_rasterization | 8 | 0.011244530003750697 |
| camera_target_lookup | 8 | 0.005041986994910985 |
| prepare_knn | 8 | 0.0034861699969042093 |
| prepare_batch | 8 | 0.0005315849848557264 |
| sample_geometry | 8 | 0.01235713594360277 |
| renderer_preparation | 8 | 0.004379282996524125 |
| spectral::source_state | 8 | 0.010434937954414636 |
| selector::row_distance | 24 | 0.015244466019794345 |
| selector::row_cutoffs_and_output | 24 | 0.01372666098177433 |
| selector::candidate_selection_float64 | 8 | 0.03034491610014811 |
| selector::count_and_scan | 8 | 0.0008632770041003823 |
| selector::allocation_metadata_read | 8 | 0.0003338090318720788 |
| selector::compact_csr | 8 | 0.0004796199791599065 |
| support::triangle_support | 8 | 0.032868426031200215 |
| spectral::triangle_coefficients | 8 | 0.019281783956103027 |
| support::kernel_triangle_tile_queue | 8 | 0.00845093498355709 |
| support::splat_forward | 8 | 0.0033626189979258925 |
| support::training_contributions | 8 | 0.0012623700313270092 |
| forward_knn | 8 | 0.0972539150097873 |
| compute_loss | 8 | 0.0007870919944252819 |
| density/0/pre_backward_step | 8 | 0.001573307963553816 |
| density/1/pre_backward_step | 8 | 0.0013859629980288446 |
| backward | 8 | 0.02122867593425326 |
| density/0/post_backward_step | 8 | 0.0003721569664776325 |
| density/1/post_backward_step | 8 | 0.0002444339625071734 |
| optimizer/0 | 8 | 0.007152244041208178 |
| optimizer/1 | 8 | 0.009136258042417467 |
| reset_knn | 8 | 0.0038446880353149027 |

Sample/triangle reuse: `[{"step": 8, "samples": 710, "unique_triangles": 710, "singleton_triangles": 710, "samples_per_triangle": 1.0}, {"step": 9, "samples": 933, "unique_triangles": 932, "singleton_triangles": 931, "samples_per_triangle": 1.0010729613733906}, {"step": 10, "samples": 570, "unique_triangles": 570, "singleton_triangles": 570, "samples_per_triangle": 1.0}, {"step": 11, "samples": 3819, "unique_triangles": 2755, "singleton_triangles": 1914, "samples_per_triangle": 1.3862068965517242}, {"step": 12, "samples": 710, "unique_triangles": 710, "singleton_triangles": 710, "samples_per_triangle": 1.0}, {"step": 13, "samples": 933, "unique_triangles": 932, "singleton_triangles": 931, "samples_per_triangle": 1.0010729613733906}, {"step": 14, "samples": 570, "unique_triangles": 570, "singleton_triangles": 570, "samples_per_triangle": 1.0}, {"step": 15, "samples": 3819, "unique_triangles": 2755, "singleton_triangles": 1914, "samples_per_triangle": 1.3862068965517242}]`.

The original loop is inherited. Original optimization policies are the default; custom HKS policies are explicitly labeled when selected. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and original plots when enabled. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
