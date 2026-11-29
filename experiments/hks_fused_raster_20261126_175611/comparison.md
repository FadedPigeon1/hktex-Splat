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
| hybrid_verify | complete |
| hybrid_train | complete |

Validation diagnostics for hybrid_verify (not performance measurements):
GPU/eager implementation checks: `True`; native-field equivalence: `True`.
Approximation accepted: `True`; initial PSNR drop dB: `4.770722374149711e-07`.
Support missing native selected weight fraction: `0.0`.
Native-candidate replay: {"samples": 1024, "candidate_ids_equal": true, "native_response_max_abs": 2.658367156982422e-05, "native_rgb_max_abs": 1.1175870895385742e-06, "native_top_ids_equal": true, "operator_rgb_max_abs": 1.6391277313232422e-07, "operator_contributions": {"ordered_ids_equal": true, "membership_equal": true, "weights_by_source_close": true, "padding_valid": true, "rows_with_different_membership": 0, "max_weight_error_same_membership": 5.4836273193359375e-06, "passed": true}, "operator_passed": true}.
Replay/native parameter VJPs all close: `True`.

**Boundary-stop experiment:** `avoid_holes=false` differs from the original default boundary policy. The table records the actual setting for each backend.


Final PSNR uses foreground-sample-weighted MSE across heldout_left, heldout_right. Per-view scores remain in result.json; initial gates and forward latency use the saved first view.

| Metric | Original HKTex | HKS camera pixels |
|---|---:|---:|
| Completed updates | N/A | 32 |
| Final kernel count | N/A | 5000 |
| Original optimise call seconds (includes setup/verification/plots) | N/A | 70.3454993860214 |
| Training interval seconds (see scope) | N/A | 7.074175611953251 |
| Forward-only median seconds (fixed input visibility) | N/A | 0.008638136030640453 |
| Complete process wall seconds | N/A | 327.3470270050457 |
| Worker body seconds (excludes interpreter entry/initial source scan) | N/A | 318.6514489609981 |
| Last sampled-batch loss | N/A | 0.10957302898168564 |
| Held-out deployed camera PSNR dB | N/A | 16.3724556277768 |
| Held-out common native-field PSNR dB | N/A | 16.37245686351546 |
| Peak allocated PyTorch bytes | N/A | 21165886976 |
| Peak reserved PyTorch bytes | N/A | 40003174400 |
| Geodesic warning calls | N/A | 0 |
| Geodesic failed-sample events | N/A | 0 |
| Tracer avoid_holes (false = boundary stop) | N/A | False |

## hybrid

Held-out camera quality: `{"native_field": {"mse": 0.023054425992092287, "psnr_db": 16.37245686351546, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.009632278233766556, "psnr_db": 20.162709810650426, "pixels": 3415, "values": 10245}, "heldout_right": {"mse": 0.03638678044080734, "psnr_db": 14.390563697682246, "pixels": 3438, "values": 10314}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh; linear radiance; PSNR reference peak=1", "reference_peak": 1.0}, "trained_backend": {"mse": 0.023054432551984402, "psnr_db": 16.3724556277768, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.009632272645831108, "psnr_db": 20.162712330106544, "pixels": 3415, "values": 10245}, "heldout_right": {"mse": 0.036386799067258835, "psnr_db": 14.39056147452237, "pixels": 3438, "values": 10314}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh; linear radiance; PSNR reference peak=1", "reference_peak": 1.0}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 21165886976, "reserved_bytes": 40003174400, "scope": "Training after initial gates, before held-out evaluation/forward latency; PyTorch allocator only"}`.
Density count-change steps (zero-based): `[]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 1024, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `244059928`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 32, "raster_seconds": 0.05014376505278051, "target_seconds": 0.17270849301712587, "raster_calls": 32, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `{"visible_pixels": 5563, "visible_triangles": 5562, "pixels_per_triangle": 1.0001797914419273, "screen_tiles": 256, "scope": "Most recent HKS camera frame; not a whole-run average"}` / `{"backend": "spectral_pixel_union", "approximate": false, "source_count": 5000, "neighbor_rank": 50, "retained_pairs": 278108, "maximum_face_support": 58, "dynamic_topology_policy": "fresh_spectral_knn_each_forward", "support_engine": "spectral_knn_triangle_union", "influence_bound": "Per-pixel float64 spectral KNN membership; no graph-hop truncation"}`.
Kernel-count trajectory: `[{"step": 0, "before": 5000, "after": 5000}, {"step": 1, "before": 5000, "after": 5000}, {"step": 2, "before": 5000, "after": 5000}, {"step": 3, "before": 5000, "after": 5000}, {"step": 4, "before": 5000, "after": 5000}, {"step": 5, "before": 5000, "after": 5000}, {"step": 6, "before": 5000, "after": 5000}, {"step": 7, "before": 5000, "after": 5000}, {"step": 8, "before": 5000, "after": 5000}, {"step": 9, "before": 5000, "after": 5000}, {"step": 10, "before": 5000, "after": 5000}, {"step": 11, "before": 5000, "after": 5000}, {"step": 12, "before": 5000, "after": 5000}, {"step": 13, "before": 5000, "after": 5000}, {"step": 14, "before": 5000, "after": 5000}, {"step": 15, "before": 5000, "after": 5000}, {"step": 16, "before": 5000, "after": 5000}, {"step": 17, "before": 5000, "after": 5000}, {"step": 18, "before": 5000, "after": 5000}, {"step": 19, "before": 5000, "after": 5000}, {"step": 20, "before": 5000, "after": 5000}, {"step": 21, "before": 5000, "after": 5000}, {"step": 22, "before": 5000, "after": 5000}, {"step": 23, "before": 5000, "after": 5000}, {"step": 24, "before": 5000, "after": 5000}, {"step": 25, "before": 5000, "after": 5000}, {"step": 26, "before": 5000, "after": 5000}, {"step": 27, "before": 5000, "after": 5000}, {"step": 28, "before": 5000, "after": 5000}, {"step": 29, "before": 5000, "after": 5000}, {"step": 30, "before": 5000, "after": 5000}, {"step": 31, "before": 5000, "after": 5000}]`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 102.90827805100707 |
| seed_and_mesh_data_setup | 5.58907922799699 |
| sampler_cache_setup | 17.68076989200199 |
| trainer_model_and_spectral_setup | 27.86999061598908 |
| controls_provenance_and_final_gpu_wait | 42.38077625900041 |
| Original-loop setup before initial receipt | 0.2779846410267055 |
| Initial receipt and RGB/VJP gates | 62.993250211002305 |

Synchronized inclusive wall times; nested stages overlap. Do not sum rows. First prepare_knn receipt/setup is excluded. Sampling and scheduler calls are not separately timed. Diagnostic overhead is included in whole-run times; use a separate unprofiled run for performance.

| Stage | Calls | Inclusive wall seconds |
|---|---:|---:|
| camera_raster::fixed_mesh_check | 8 | 0.03334021585760638 |
| camera_raster::project | 8 | 0.0017837710329331458 |
| camera_raster::rasterize | 8 | 0.008861251058988273 |
| camera_raster::decode | 8 | 0.0005338980117812753 |
| camera_rasterization | 8 | 0.04520407895324752 |
| camera_target_lookup | 8 | 0.004698019998613745 |
| camera_target_lighting | 8 | 0.001612753956578672 |
| prepare_knn | 8 | 0.00321945984615013 |
| prepare_batch | 8 | 0.0004973141476511955 |
| sample_geometry | 8 | 0.07869357994059101 |
| renderer_preparation | 8 | 0.001920886046718806 |
| spectral::source_state | 8 | 0.004394896968733519 |
| selector::spectral_pixel_candidates | 8 | 0.020301932061556727 |
| selector::spectral_triangle_union | 8 | 0.0053620769758708775 |
| support::triangle_support | 8 | 0.026473022997379303 |
| spectral::triangle_coefficients | 8 | 0.01019570283824578 |
| support::kernel_triangle_tile_queue | 8 | 0.005217337049543858 |
| support::splat_forward | 8 | 0.0029761429759673774 |
| material_lighting | 8 | 0.000986484985332936 |
| forward_knn | 8 | 0.13498999300645664 |
| compute_loss | 8 | 0.0007528130081482232 |
| density/0/pre_backward_step | 8 | 0.00035994802601635456 |
| density/1/pre_backward_step | 8 | 0.0002245190553367138 |
| backward | 8 | 0.0247362430091016 |
| density/0/post_backward_step | 8 | 0.0003560769255273044 |
| density/1/post_backward_step | 8 | 0.00023617508122697473 |
| optimizer/0 | 8 | 0.006899014988448471 |
| optimizer/1 | 8 | 0.008350832911673933 |
| reset_knn | 8 | 0.0005564949824474752 |

Sample/triangle reuse: `[{"step": 16, "samples": 2851, "unique_triangles": 2851, "singleton_triangles": 2851, "samples_per_triangle": 1.0}, {"step": 17, "samples": 2131, "unique_triangles": 2130, "singleton_triangles": 2129, "samples_per_triangle": 1.0004694835680752}, {"step": 18, "samples": 3152, "unique_triangles": 3152, "singleton_triangles": 3152, "samples_per_triangle": 1.0}, {"step": 19, "samples": 5563, "unique_triangles": 5562, "singleton_triangles": 5561, "samples_per_triangle": 1.0001797914419273}, {"step": 20, "samples": 2851, "unique_triangles": 2851, "singleton_triangles": 2851, "samples_per_triangle": 1.0}, {"step": 21, "samples": 2131, "unique_triangles": 2130, "singleton_triangles": 2129, "samples_per_triangle": 1.0004694835680752}, {"step": 22, "samples": 3152, "unique_triangles": 3152, "singleton_triangles": 3152, "samples_per_triangle": 1.0}, {"step": 23, "samples": 5563, "unique_triangles": 5562, "singleton_triangles": 5561, "samples_per_triangle": 1.0001797914419273}]`.

The original loop is inherited. Original optimization policies are required; retired custom HKS policies are not supported. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and original plots when enabled. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
