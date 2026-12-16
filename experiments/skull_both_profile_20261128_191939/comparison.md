# Original HKTex versus HKS: rasterized camera training

Rasterized camera pixels for both; visibility policy fresh; real screen tiles; no importance pool. Inherited original optimisation loop; native density/optimizers stay original. Requested HKS policies are recorded explicitly. Adaptive sampling and density decisions may diverge after learning diverges. No speedup claim is inferred from these experimental full-training records.

**Stage profiling enabled: diagnostic timings include synchronization overhead.**

HKS fixed sampling-probability cache: `False`; training plots: `False`.

Conservative support pruning requested: `none` (eligible shapes only).

Corner coefficient execution: `parallel`.

Persistent candidate index: `none`; live coefficients are recomputed.

**Approximation experiment:** strict GPU/eager operator checks remain required. Initial target PSNR may be up to 0.5 dB below native. Final quality and speed are unvalidated until measured.

**Spectral-support HKS:** global per-pixel float64 KNN, triangle-union coefficients and per-pixel membership filtering; no hop truncation. GPU/eager and native-field checks remain required.

Association: global spectral pixel KNN inverted into kernel/triangle support; legacy selector-merge setting is inactive.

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
| native_train | complete |
| hybrid_train | complete |

Validation diagnostics for hybrid_verify (not performance measurements):
GPU/eager implementation checks: `True`; native-field equivalence: `True`.
Approximation accepted: `True`; initial PSNR drop dB: `9.703203582770232e-07`.
Support missing native selected weight fraction: `0.0`.
Native-candidate replay: {"samples": 1024, "candidate_ids_equal": true, "native_response_max_abs": 2.7477741241455078e-05, "native_rgb_max_abs": 2.8423964977264404e-06, "native_top_ids_equal": true, "operator_rgb_max_abs": 9.685754776000977e-08, "operator_contributions": {"ordered_ids_equal": true, "membership_equal": true, "weights_by_source_close": true, "padding_valid": true, "rows_with_different_membership": 0, "max_weight_error_same_membership": 6.258487701416016e-06, "passed": true}, "operator_passed": true}.
Replay/native parameter VJPs all close: `True`.

**Boundary-stop experiment:** `avoid_holes=false` differs from the original default boundary policy. The table records the actual setting for each backend.


Final PSNR uses foreground-sample-weighted MSE across heldout_left, heldout_right. Per-view scores remain in result.json; initial gates and forward latency use the saved first view.

| Metric | Original HKTex | HKS camera pixels |
|---|---:|---:|
| Completed updates | 160 | 160 |
| Final kernel count | 5000 | 5000 |
| Original optimise call seconds (includes setup/verification/plots) | 36.491236300964374 | 33.19621148495935 |
| Training interval seconds (see scope) | 5.615600593970157 | 4.381043274013791 |
| Forward-only median seconds (fixed input visibility) | 0.011697861016727984 | 0.007666299992706627 |
| Complete process wall seconds | 200.2881583000417 | 191.96437308500754 |
| Worker body seconds (excludes interpreter entry/initial source scan) | 195.32554182596505 | 187.1044342450332 |
| Last sampled-batch loss | 0.008909516967833042 | 0.008927205577492714 |
| Held-out deployed camera PSNR dB | 25.697854168664342 | 25.705738050251075 |
| Held-out common native-field PSNR dB | 25.697854168664342 | 25.705725532425895 |
| Peak allocated PyTorch bytes | 24619050496 | 21198300672 |
| Peak reserved PyTorch bytes | 39969619968 | 39998980096 |
| Geodesic warning calls | 0 | 0 |
| Geodesic failed-sample events | 0 | 0 |
| Tracer avoid_holes (false = boundary stop) | False | False |

Matched controls and initial model/RNG/pool/held-out receipts: True.
Identical camera metadata trajectory (not pixel content): True.

## native

Held-out camera quality: `{"native_field": {"mse": 0.0026928650089017053, "psnr_db": 25.697854168664342, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.0016859658062458038, "psnr_db": 27.73151237723941, "pixels": 3415, "values": 10245}, "heldout_right": {"mse": 0.0036930281203240156, "psnr_db": 24.326173854291582, "pixels": 3438, "values": 10314}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh; linear radiance; PSNR reference peak=1", "reference_peak": 1.0}, "trained_backend": {"mse": 0.0026928650089017053, "psnr_db": 25.697854168664342, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.0016859658062458038, "psnr_db": 27.73151237723941, "pixels": 3415, "values": 10245}, "heldout_right": {"mse": 0.0036930281203240156, "psnr_db": 24.326173854291582, "pixels": 3438, "values": 10314}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh; linear radiance; PSNR reference peak=1", "reference_peak": 1.0}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 24619050496, "reserved_bytes": 39969619968, "scope": "Training after initial gates, before held-out evaluation/forward latency; PyTorch allocator only"}`.
Density count-change steps (zero-based): `[]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 1024, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `244059928`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 160, "raster_seconds": 0.27078134124167264, "target_seconds": 2.1194609076483175, "raster_calls": 160, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `null` / `null`.
Kernel-count trajectory: `[{"step": 0, "before": 5000, "after": 5000}, {"step": 1, "before": 5000, "after": 5000}, {"step": 2, "before": 5000, "after": 5000}, {"step": 3, "before": 5000, "after": 5000}, {"step": 4, "before": 5000, "after": 5000}, {"step": 5, "before": 5000, "after": 5000}, {"step": 6, "before": 5000, "after": 5000}, {"step": 7, "before": 5000, "after": 5000}, {"step": 8, "before": 5000, "after": 5000}, {"step": 9, "before": 5000, "after": 5000}, {"step": 10, "before": 5000, "after": 5000}, {"step": 11, "before": 5000, "after": 5000}, {"step": 12, "before": 5000, "after": 5000}, {"step": 13, "before": 5000, "after": 5000}, {"step": 14, "before": 5000, "after": 5000}, {"step": 15, "before": 5000, "after": 5000}, {"step": 16, "before": 5000, "after": 5000}, {"step": 17, "before": 5000, "after": 5000}, {"step": 18, "before": 5000, "after": 5000}, {"step": 19, "before": 5000, "after": 5000}, {"step": 20, "before": 5000, "after": 5000}, {"step": 21, "before": 5000, "after": 5000}, {"step": 22, "before": 5000, "after": 5000}, {"step": 23, "before": 5000, "after": 5000}, {"step": 24, "before": 5000, "after": 5000}, {"step": 25, "before": 5000, "after": 5000}, {"step": 26, "before": 5000, "after": 5000}, {"step": 27, "before": 5000, "after": 5000}, {"step": 28, "before": 5000, "after": 5000}, {"step": 29, "before": 5000, "after": 5000}, {"step": 30, "before": 5000, "after": 5000}, {"step": 31, "before": 5000, "after": 5000}, {"step": 32, "before": 5000, "after": 5000}, {"step": 33, "before": 5000, "after": 5000}, {"step": 34, "before": 5000, "after": 5000}, {"step": 35, "before": 5000, "after": 5000}, {"step": 36, "before": 5000, "after": 5000}, {"step": 37, "before": 5000, "after": 5000}, {"step": 38, "before": 5000, "after": 5000}, {"step": 39, "before": 5000, "after": 5000}, {"step": 40, "before": 5000, "after": 5000}, {"step": 41, "before": 5000, "after": 5000}, {"step": 42, "before": 5000, "after": 5000}, {"step": 43, "before": 5000, "after": 5000}, {"step": 44, "before": 5000, "after": 5000}, {"step": 45, "before": 5000, "after": 5000}, {"step": 46, "before": 5000, "after": 5000}, {"step": 47, "before": 5000, "after": 5000}, {"step": 48, "before": 5000, "after": 5000}, {"step": 49, "before": 5000, "after": 5000}, {"step": 50, "before": 5000, "after": 5000}, {"step": 51, "before": 5000, "after": 5000}, {"step": 52, "before": 5000, "after": 5000}, {"step": 53, "before": 5000, "after": 5000}, {"step": 54, "before": 5000, "after": 5000}, {"step": 55, "before": 5000, "after": 5000}, {"step": 56, "before": 5000, "after": 5000}, {"step": 57, "before": 5000, "after": 5000}, {"step": 58, "before": 5000, "after": 5000}, {"step": 59, "before": 5000, "after": 5000}, {"step": 60, "before": 5000, "after": 5000}, {"step": 61, "before": 5000, "after": 5000}, {"step": 62, "before": 5000, "after": 5000}, {"step": 63, "before": 5000, "after": 5000}, {"step": 64, "before": 5000, "after": 5000}, {"step": 65, "before": 5000, "after": 5000}, {"step": 66, "before": 5000, "after": 5000}, {"step": 67, "before": 5000, "after": 5000}, {"step": 68, "before": 5000, "after": 5000}, {"step": 69, "before": 5000, "after": 5000}, {"step": 70, "before": 5000, "after": 5000}, {"step": 71, "before": 5000, "after": 5000}, {"step": 72, "before": 5000, "after": 5000}, {"step": 73, "before": 5000, "after": 5000}, {"step": 74, "before": 5000, "after": 5000}, {"step": 75, "before": 5000, "after": 5000}, {"step": 76, "before": 5000, "after": 5000}, {"step": 77, "before": 5000, "after": 5000}, {"step": 78, "before": 5000, "after": 5000}, {"step": 79, "before": 5000, "after": 5000}, {"step": 80, "before": 5000, "after": 5000}, {"step": 81, "before": 5000, "after": 5000}, {"step": 82, "before": 5000, "after": 5000}, {"step": 83, "before": 5000, "after": 5000}, {"step": 84, "before": 5000, "after": 5000}, {"step": 85, "before": 5000, "after": 5000}, {"step": 86, "before": 5000, "after": 5000}, {"step": 87, "before": 5000, "after": 5000}, {"step": 88, "before": 5000, "after": 5000}, {"step": 89, "before": 5000, "after": 5000}, {"step": 90, "before": 5000, "after": 5000}, {"step": 91, "before": 5000, "after": 5000}, {"step": 92, "before": 5000, "after": 5000}, {"step": 93, "before": 5000, "after": 5000}, {"step": 94, "before": 5000, "after": 5000}, {"step": 95, "before": 5000, "after": 5000}, {"step": 96, "before": 5000, "after": 5000}, {"step": 97, "before": 5000, "after": 5000}, {"step": 98, "before": 5000, "after": 5000}, {"step": 99, "before": 5000, "after": 5000}, {"step": 100, "before": 5000, "after": 5000}, {"step": 101, "before": 5000, "after": 5000}, {"step": 102, "before": 5000, "after": 5000}, {"step": 103, "before": 5000, "after": 5000}, {"step": 104, "before": 5000, "after": 5000}, {"step": 105, "before": 5000, "after": 5000}, {"step": 106, "before": 5000, "after": 5000}, {"step": 107, "before": 5000, "after": 5000}, {"step": 108, "before": 5000, "after": 5000}, {"step": 109, "before": 5000, "after": 5000}, {"step": 110, "before": 5000, "after": 5000}, {"step": 111, "before": 5000, "after": 5000}, {"step": 112, "before": 5000, "after": 5000}, {"step": 113, "before": 5000, "after": 5000}, {"step": 114, "before": 5000, "after": 5000}, {"step": 115, "before": 5000, "after": 5000}, {"step": 116, "before": 5000, "after": 5000}, {"step": 117, "before": 5000, "after": 5000}, {"step": 118, "before": 5000, "after": 5000}, {"step": 119, "before": 5000, "after": 5000}, {"step": 120, "before": 5000, "after": 5000}, {"step": 121, "before": 5000, "after": 5000}, {"step": 122, "before": 5000, "after": 5000}, {"step": 123, "before": 5000, "after": 5000}, {"step": 124, "before": 5000, "after": 5000}, {"step": 125, "before": 5000, "after": 5000}, {"step": 126, "before": 5000, "after": 5000}, {"step": 127, "before": 5000, "after": 5000}, {"step": 128, "before": 5000, "after": 5000}, {"step": 129, "before": 5000, "after": 5000}, {"step": 130, "before": 5000, "after": 5000}, {"step": 131, "before": 5000, "after": 5000}, {"step": 132, "before": 5000, "after": 5000}, {"step": 133, "before": 5000, "after": 5000}, {"step": 134, "before": 5000, "after": 5000}, {"step": 135, "before": 5000, "after": 5000}, {"step": 136, "before": 5000, "after": 5000}, {"step": 137, "before": 5000, "after": 5000}, {"step": 138, "before": 5000, "after": 5000}, {"step": 139, "before": 5000, "after": 5000}, {"step": 140, "before": 5000, "after": 5000}, {"step": 141, "before": 5000, "after": 5000}, {"step": 142, "before": 5000, "after": 5000}, {"step": 143, "before": 5000, "after": 5000}, {"step": 144, "before": 5000, "after": 5000}, {"step": 145, "before": 5000, "after": 5000}, {"step": 146, "before": 5000, "after": 5000}, {"step": 147, "before": 5000, "after": 5000}, {"step": 148, "before": 5000, "after": 5000}, {"step": 149, "before": 5000, "after": 5000}, {"step": 150, "before": 5000, "after": 5000}, {"step": 151, "before": 5000, "after": 5000}, {"step": 152, "before": 5000, "after": 5000}, {"step": 153, "before": 5000, "after": 5000}, {"step": 154, "before": 5000, "after": 5000}, {"step": 155, "before": 5000, "after": 5000}, {"step": 156, "before": 5000, "after": 5000}, {"step": 157, "before": 5000, "after": 5000}, {"step": 158, "before": 5000, "after": 5000}, {"step": 159, "before": 5000, "after": 5000}]`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 34.666241796978284 |
| seed_and_mesh_data_setup | 5.10663494898472 |
| sampler_cache_setup | 1.8200474990298972 |
| trainer_model_and_spectral_setup | 24.49092595401453 |
| controls_provenance_and_final_gpu_wait | 42.64508113195188 |
| Original-loop setup before initial receipt | 2.02548992598895 |
| Initial receipt and RGB/VJP gates | 28.85006082500331 |

Synchronized inclusive wall times; nested stages overlap. Do not sum rows. First prepare_knn receipt/setup is excluded. Sampling and scheduler calls are not separately timed. Diagnostic overhead is included in whole-run times; use a separate unprofiled run for performance.

| Stage | Calls | Inclusive wall seconds |
|---|---:|---:|
| camera_raster::fixed_mesh_check | 8 | 0.03140711406012997 |
| camera_raster::project | 8 | 0.003335747926030308 |
| camera_raster::rasterize | 8 | 0.008424597966950387 |
| camera_raster::decode | 8 | 0.0015183300129137933 |
| camera_rasterization | 8 | 0.045439871959388256 |
| camera_target_lookup | 8 | 0.004739712981972843 |
| camera_target_lighting | 8 | 0.0016224240534938872 |
| prepare_knn | 8 | 0.012307790922932327 |
| prepare_batch | 8 | 0.06376078008906916 |
| forward_knn | 8 | 0.008418211888056248 |
| compute_loss | 8 | 0.0008121310384012759 |
| density/0/pre_backward_step | 8 | 0.000455147004686296 |
| density/1/pre_backward_step | 8 | 0.0003144549555145204 |
| backward | 8 | 0.04391929600387812 |
| density/0/post_backward_step | 8 | 0.0004788019577972591 |
| density/1/post_backward_step | 8 | 0.0002505900338292122 |
| optimizer/0 | 8 | 0.007101399009115994 |
| optimizer/1 | 8 | 0.00860761693911627 |
| reset_knn | 8 | 0.0008334629237651825 |

Sample/triangle reuse: `[]`.

## hybrid

Held-out camera quality: `{"native_field": {"mse": 0.0026879887501124115, "psnr_db": 25.705725532425895, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.0017020843224599957, "psnr_db": 27.69018928462975, "pixels": 3415, "values": 10245}, "heldout_right": {"mse": 0.003667297540232539, "psnr_db": 24.356538528321533, "pixels": 3438, "values": 10314}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh; linear radiance; PSNR reference peak=1", "reference_peak": 1.0}, "trained_backend": {"mse": 0.0026879810024374668, "psnr_db": 25.705738050251075, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.0017020783852785826, "psnr_db": 27.690204433641984, "pixels": 3415, "values": 10245}, "heldout_right": {"mse": 0.0036672879941761494, "psnr_db": 24.356549833117406, "pixels": 3438, "values": 10314}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh; linear radiance; PSNR reference peak=1", "reference_peak": 1.0}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 21198300672, "reserved_bytes": 39998980096, "scope": "Training after initial gates, before held-out evaluation/forward latency; PyTorch allocator only"}`.
Density count-change steps (zero-based): `[]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 1024, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `244059928`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 160, "raster_seconds": 0.22459630627417937, "target_seconds": 0.23056279047159478, "raster_calls": 160, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `{"visible_pixels": 5563, "visible_triangles": 5562, "pixels_per_triangle": 1.0001797914419273, "screen_tiles": 256, "scope": "Most recent HKS camera frame; not a whole-run average"}` / `{"backend": "spectral_pixel_union", "approximate": false, "source_count": 5000, "neighbor_rank": 50, "retained_pairs": 278108, "maximum_face_support": 58, "dynamic_topology_policy": "fresh_spectral_knn_each_forward", "support_engine": "spectral_knn_triangle_union", "influence_bound": "Per-pixel float64 spectral KNN membership; no graph-hop truncation"}`.
Kernel-count trajectory: `[{"step": 0, "before": 5000, "after": 5000}, {"step": 1, "before": 5000, "after": 5000}, {"step": 2, "before": 5000, "after": 5000}, {"step": 3, "before": 5000, "after": 5000}, {"step": 4, "before": 5000, "after": 5000}, {"step": 5, "before": 5000, "after": 5000}, {"step": 6, "before": 5000, "after": 5000}, {"step": 7, "before": 5000, "after": 5000}, {"step": 8, "before": 5000, "after": 5000}, {"step": 9, "before": 5000, "after": 5000}, {"step": 10, "before": 5000, "after": 5000}, {"step": 11, "before": 5000, "after": 5000}, {"step": 12, "before": 5000, "after": 5000}, {"step": 13, "before": 5000, "after": 5000}, {"step": 14, "before": 5000, "after": 5000}, {"step": 15, "before": 5000, "after": 5000}, {"step": 16, "before": 5000, "after": 5000}, {"step": 17, "before": 5000, "after": 5000}, {"step": 18, "before": 5000, "after": 5000}, {"step": 19, "before": 5000, "after": 5000}, {"step": 20, "before": 5000, "after": 5000}, {"step": 21, "before": 5000, "after": 5000}, {"step": 22, "before": 5000, "after": 5000}, {"step": 23, "before": 5000, "after": 5000}, {"step": 24, "before": 5000, "after": 5000}, {"step": 25, "before": 5000, "after": 5000}, {"step": 26, "before": 5000, "after": 5000}, {"step": 27, "before": 5000, "after": 5000}, {"step": 28, "before": 5000, "after": 5000}, {"step": 29, "before": 5000, "after": 5000}, {"step": 30, "before": 5000, "after": 5000}, {"step": 31, "before": 5000, "after": 5000}, {"step": 32, "before": 5000, "after": 5000}, {"step": 33, "before": 5000, "after": 5000}, {"step": 34, "before": 5000, "after": 5000}, {"step": 35, "before": 5000, "after": 5000}, {"step": 36, "before": 5000, "after": 5000}, {"step": 37, "before": 5000, "after": 5000}, {"step": 38, "before": 5000, "after": 5000}, {"step": 39, "before": 5000, "after": 5000}, {"step": 40, "before": 5000, "after": 5000}, {"step": 41, "before": 5000, "after": 5000}, {"step": 42, "before": 5000, "after": 5000}, {"step": 43, "before": 5000, "after": 5000}, {"step": 44, "before": 5000, "after": 5000}, {"step": 45, "before": 5000, "after": 5000}, {"step": 46, "before": 5000, "after": 5000}, {"step": 47, "before": 5000, "after": 5000}, {"step": 48, "before": 5000, "after": 5000}, {"step": 49, "before": 5000, "after": 5000}, {"step": 50, "before": 5000, "after": 5000}, {"step": 51, "before": 5000, "after": 5000}, {"step": 52, "before": 5000, "after": 5000}, {"step": 53, "before": 5000, "after": 5000}, {"step": 54, "before": 5000, "after": 5000}, {"step": 55, "before": 5000, "after": 5000}, {"step": 56, "before": 5000, "after": 5000}, {"step": 57, "before": 5000, "after": 5000}, {"step": 58, "before": 5000, "after": 5000}, {"step": 59, "before": 5000, "after": 5000}, {"step": 60, "before": 5000, "after": 5000}, {"step": 61, "before": 5000, "after": 5000}, {"step": 62, "before": 5000, "after": 5000}, {"step": 63, "before": 5000, "after": 5000}, {"step": 64, "before": 5000, "after": 5000}, {"step": 65, "before": 5000, "after": 5000}, {"step": 66, "before": 5000, "after": 5000}, {"step": 67, "before": 5000, "after": 5000}, {"step": 68, "before": 5000, "after": 5000}, {"step": 69, "before": 5000, "after": 5000}, {"step": 70, "before": 5000, "after": 5000}, {"step": 71, "before": 5000, "after": 5000}, {"step": 72, "before": 5000, "after": 5000}, {"step": 73, "before": 5000, "after": 5000}, {"step": 74, "before": 5000, "after": 5000}, {"step": 75, "before": 5000, "after": 5000}, {"step": 76, "before": 5000, "after": 5000}, {"step": 77, "before": 5000, "after": 5000}, {"step": 78, "before": 5000, "after": 5000}, {"step": 79, "before": 5000, "after": 5000}, {"step": 80, "before": 5000, "after": 5000}, {"step": 81, "before": 5000, "after": 5000}, {"step": 82, "before": 5000, "after": 5000}, {"step": 83, "before": 5000, "after": 5000}, {"step": 84, "before": 5000, "after": 5000}, {"step": 85, "before": 5000, "after": 5000}, {"step": 86, "before": 5000, "after": 5000}, {"step": 87, "before": 5000, "after": 5000}, {"step": 88, "before": 5000, "after": 5000}, {"step": 89, "before": 5000, "after": 5000}, {"step": 90, "before": 5000, "after": 5000}, {"step": 91, "before": 5000, "after": 5000}, {"step": 92, "before": 5000, "after": 5000}, {"step": 93, "before": 5000, "after": 5000}, {"step": 94, "before": 5000, "after": 5000}, {"step": 95, "before": 5000, "after": 5000}, {"step": 96, "before": 5000, "after": 5000}, {"step": 97, "before": 5000, "after": 5000}, {"step": 98, "before": 5000, "after": 5000}, {"step": 99, "before": 5000, "after": 5000}, {"step": 100, "before": 5000, "after": 5000}, {"step": 101, "before": 5000, "after": 5000}, {"step": 102, "before": 5000, "after": 5000}, {"step": 103, "before": 5000, "after": 5000}, {"step": 104, "before": 5000, "after": 5000}, {"step": 105, "before": 5000, "after": 5000}, {"step": 106, "before": 5000, "after": 5000}, {"step": 107, "before": 5000, "after": 5000}, {"step": 108, "before": 5000, "after": 5000}, {"step": 109, "before": 5000, "after": 5000}, {"step": 110, "before": 5000, "after": 5000}, {"step": 111, "before": 5000, "after": 5000}, {"step": 112, "before": 5000, "after": 5000}, {"step": 113, "before": 5000, "after": 5000}, {"step": 114, "before": 5000, "after": 5000}, {"step": 115, "before": 5000, "after": 5000}, {"step": 116, "before": 5000, "after": 5000}, {"step": 117, "before": 5000, "after": 5000}, {"step": 118, "before": 5000, "after": 5000}, {"step": 119, "before": 5000, "after": 5000}, {"step": 120, "before": 5000, "after": 5000}, {"step": 121, "before": 5000, "after": 5000}, {"step": 122, "before": 5000, "after": 5000}, {"step": 123, "before": 5000, "after": 5000}, {"step": 124, "before": 5000, "after": 5000}, {"step": 125, "before": 5000, "after": 5000}, {"step": 126, "before": 5000, "after": 5000}, {"step": 127, "before": 5000, "after": 5000}, {"step": 128, "before": 5000, "after": 5000}, {"step": 129, "before": 5000, "after": 5000}, {"step": 130, "before": 5000, "after": 5000}, {"step": 131, "before": 5000, "after": 5000}, {"step": 132, "before": 5000, "after": 5000}, {"step": 133, "before": 5000, "after": 5000}, {"step": 134, "before": 5000, "after": 5000}, {"step": 135, "before": 5000, "after": 5000}, {"step": 136, "before": 5000, "after": 5000}, {"step": 137, "before": 5000, "after": 5000}, {"step": 138, "before": 5000, "after": 5000}, {"step": 139, "before": 5000, "after": 5000}, {"step": 140, "before": 5000, "after": 5000}, {"step": 141, "before": 5000, "after": 5000}, {"step": 142, "before": 5000, "after": 5000}, {"step": 143, "before": 5000, "after": 5000}, {"step": 144, "before": 5000, "after": 5000}, {"step": 145, "before": 5000, "after": 5000}, {"step": 146, "before": 5000, "after": 5000}, {"step": 147, "before": 5000, "after": 5000}, {"step": 148, "before": 5000, "after": 5000}, {"step": 149, "before": 5000, "after": 5000}, {"step": 150, "before": 5000, "after": 5000}, {"step": 151, "before": 5000, "after": 5000}, {"step": 152, "before": 5000, "after": 5000}, {"step": 153, "before": 5000, "after": 5000}, {"step": 154, "before": 5000, "after": 5000}, {"step": 155, "before": 5000, "after": 5000}, {"step": 156, "before": 5000, "after": 5000}, {"step": 157, "before": 5000, "after": 5000}, {"step": 158, "before": 5000, "after": 5000}, {"step": 159, "before": 5000, "after": 5000}]`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 27.63280682300683 |
| seed_and_mesh_data_setup | 5.126144423033111 |
| sampler_cache_setup | 3.566763937007636 |
| trainer_model_and_spectral_setup | 23.98315358196851 |
| controls_provenance_and_final_gpu_wait | 43.56325433799066 |
| Original-loop setup before initial receipt | 0.11025435995543376 |
| Initial receipt and RGB/VJP gates | 28.70482060901122 |

Synchronized inclusive wall times; nested stages overlap. Do not sum rows. First prepare_knn receipt/setup is excluded. Sampling and scheduler calls are not separately timed. Diagnostic overhead is included in whole-run times; use a separate unprofiled run for performance.

| Stage | Calls | Inclusive wall seconds |
|---|---:|---:|
| camera_raster::project | 8 | 0.001964644994586706 |
| camera_raster::rasterize | 8 | 0.008415194053668529 |
| camera_raster::decode | 8 | 0.0005460180691443384 |
| camera_raster::fixed_mesh_check | 8 | 0.022903382079675794 |
| camera_rasterization | 8 | 0.03445429290877655 |
| camera_target_lookup | 8 | 0.005081698065623641 |
| camera_target_lighting | 8 | 0.00167409103596583 |
| prepare_knn | 8 | 0.00345877290237695 |
| prepare_batch | 8 | 0.0005407980061136186 |
| sample_geometry | 8 | 0.007004835992120206 |
| renderer_preparation | 8 | 0.0019354319665580988 |
| spectral::source_state | 8 | 0.0045776740298606455 |
| selector::spectral_pixel_candidates | 8 | 0.018029244034551084 |
| selector::spectral_triangle_union | 8 | 0.003912096086423844 |
| support::triangle_support | 8 | 0.02279747190186754 |
| spectral::triangle_coefficients | 8 | 0.009487957984674722 |
| support::spectral_pixel_tile_setup | 8 | 0.0023994179791770875 |
| support::splat_forward | 8 | 0.00277786108199507 |
| material_lighting | 8 | 0.0010568349389359355 |
| forward_knn | 8 | 0.05647139000939205 |
| compute_loss | 8 | 0.000827902986202389 |
| density/0/pre_backward_step | 8 | 0.00038214889355003834 |
| density/1/pre_backward_step | 8 | 0.00023582897847518325 |
| backward::triangle_coefficients | 8 | 0.009622890909668058 |
| backward::spectral_source | 8 | 0.0010820829775184393 |
| backward | 8 | 0.023302892048377544 |
| density/0/post_backward_step | 8 | 0.0003901209565810859 |
| density/1/post_backward_step | 8 | 0.00025562895461916924 |
| optimizer/0 | 8 | 0.0073991380631923676 |
| optimizer/1 | 8 | 0.008658142003696412 |
| reset_knn | 8 | 0.0005902459961362183 |

Sample/triangle reuse: `[{"step": 100, "samples": 2851, "unique_triangles": 2851, "singleton_triangles": 2851, "samples_per_triangle": 1.0}, {"step": 101, "samples": 2131, "unique_triangles": 2130, "singleton_triangles": 2129, "samples_per_triangle": 1.0004694835680752}, {"step": 102, "samples": 3152, "unique_triangles": 3152, "singleton_triangles": 3152, "samples_per_triangle": 1.0}, {"step": 103, "samples": 5563, "unique_triangles": 5562, "singleton_triangles": 5561, "samples_per_triangle": 1.0001797914419273}, {"step": 104, "samples": 2851, "unique_triangles": 2851, "singleton_triangles": 2851, "samples_per_triangle": 1.0}, {"step": 105, "samples": 2131, "unique_triangles": 2130, "singleton_triangles": 2129, "samples_per_triangle": 1.0004694835680752}, {"step": 106, "samples": 3152, "unique_triangles": 3152, "singleton_triangles": 3152, "samples_per_triangle": 1.0}, {"step": 107, "samples": 5563, "unique_triangles": 5562, "singleton_triangles": 5561, "samples_per_triangle": 1.0001797914419273}]`.

The original loop is inherited. Original optimization policies are required; retired custom HKS policies are not supported. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and original plots when enabled. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
