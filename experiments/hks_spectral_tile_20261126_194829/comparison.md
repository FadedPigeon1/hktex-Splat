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
Approximation accepted: `True`; initial PSNR drop dB: `-5.490682844671636e-07`.
Support missing native selected weight fraction: `0.0`.
Native-candidate replay: {"samples": 943, "candidate_ids_equal": true, "native_response_max_abs": 9.417533874511719e-06, "native_rgb_max_abs": 3.7997961044311523e-06, "native_top_ids_equal": true, "operator_rgb_max_abs": 3.2782554626464844e-07, "operator_contributions": {"ordered_ids_equal": true, "membership_equal": true, "weights_by_source_close": true, "padding_valid": true, "rows_with_different_membership": 0, "max_weight_error_same_membership": 4.112720489501953e-06, "passed": true}, "operator_passed": true}.
Replay/native parameter VJPs all close: `True`.

**Boundary-stop experiment:** `avoid_holes=false` differs from the original default boundary policy. The table records the actual setting for each backend.


Final PSNR uses foreground-sample-weighted MSE across heldout_left, heldout_right. Per-view scores remain in result.json; initial gates and forward latency use the saved first view.

| Metric | Original HKTex | HKS camera pixels |
|---|---:|---:|
| Completed updates | N/A | 32 |
| Final kernel count | N/A | 5000 |
| Original optimise call seconds (includes setup/verification/plots) | N/A | 55.63258089401643 |
| Training interval seconds (see scope) | N/A | 2.5440218489966355 |
| Forward-only median seconds (fixed input visibility) | N/A | 0.009192236000671983 |
| Complete process wall seconds | N/A | 195.94900906900875 |
| Worker body seconds (excludes interpreter entry/initial source scan) | N/A | 177.85743896200438 |
| Last sampled-batch loss | N/A | 0.23474861681461334 |
| Held-out deployed camera PSNR dB | N/A | 12.734465739481756 |
| Held-out common native-field PSNR dB | N/A | 12.734332875168224 |
| Peak allocated PyTorch bytes | N/A | 1546724864 |
| Peak reserved PyTorch bytes | N/A | 2432696320 |
| Geodesic warning calls | N/A | 0 |
| Geodesic failed-sample events | N/A | 0 |
| Tracer avoid_holes (false = boundary stop) | N/A | False |

## hybrid

Held-out camera quality: `{"native_field": {"mse": 0.053280306253860245, "psnr_db": 12.734332875168224, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.024419991299510002, "psnr_db": 16.122544951239565, "pixels": 4580, "values": 13740}, "heldout_right": {"mse": 0.08811040967702866, "psnr_db": 10.549727794628003, "pixels": 3795, "values": 11385}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh; linear radiance; PSNR reference peak=1", "reference_peak": 1.0}, "trained_backend": {"mse": 0.05327867626699049, "psnr_db": 12.734465739481756, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.02441825158894062, "psnr_db": 16.122854359054436, "pixels": 4580, "values": 13740}, "heldout_right": {"mse": 0.08810891211032867, "psnr_db": 10.549801610024351, "pixels": 3795, "values": 11385}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh; linear radiance; PSNR reference peak=1", "reference_peak": 1.0}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 1546724864, "reserved_bytes": 2432696320, "scope": "Training after initial gates, before held-out evaluation/forward latency; PyTorch allocator only"}`.
Density count-change steps (zero-based): `[]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 1024, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `2534736`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 32, "raster_seconds": 0.02562234693323262, "target_seconds": 0.1515046939603053, "raster_calls": 32, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `{"visible_pixels": 6568, "visible_triangles": 5059, "pixels_per_triangle": 1.2982802925479344, "screen_tiles": 256, "scope": "Most recent HKS camera frame; not a whole-run average"}` / `{"backend": "spectral_pixel_union", "approximate": false, "source_count": 5000, "neighbor_rank": 50, "retained_pairs": 258220, "maximum_face_support": 62, "dynamic_topology_policy": "fresh_spectral_knn_each_forward", "support_engine": "spectral_knn_triangle_union", "influence_bound": "Per-pixel float64 spectral KNN membership; no graph-hop truncation"}`.
Kernel-count trajectory: `[{"step": 0, "before": 5000, "after": 5000}, {"step": 1, "before": 5000, "after": 5000}, {"step": 2, "before": 5000, "after": 5000}, {"step": 3, "before": 5000, "after": 5000}, {"step": 4, "before": 5000, "after": 5000}, {"step": 5, "before": 5000, "after": 5000}, {"step": 6, "before": 5000, "after": 5000}, {"step": 7, "before": 5000, "after": 5000}, {"step": 8, "before": 5000, "after": 5000}, {"step": 9, "before": 5000, "after": 5000}, {"step": 10, "before": 5000, "after": 5000}, {"step": 11, "before": 5000, "after": 5000}, {"step": 12, "before": 5000, "after": 5000}, {"step": 13, "before": 5000, "after": 5000}, {"step": 14, "before": 5000, "after": 5000}, {"step": 15, "before": 5000, "after": 5000}, {"step": 16, "before": 5000, "after": 5000}, {"step": 17, "before": 5000, "after": 5000}, {"step": 18, "before": 5000, "after": 5000}, {"step": 19, "before": 5000, "after": 5000}, {"step": 20, "before": 5000, "after": 5000}, {"step": 21, "before": 5000, "after": 5000}, {"step": 22, "before": 5000, "after": 5000}, {"step": 23, "before": 5000, "after": 5000}, {"step": 24, "before": 5000, "after": 5000}, {"step": 25, "before": 5000, "after": 5000}, {"step": 26, "before": 5000, "after": 5000}, {"step": 27, "before": 5000, "after": 5000}, {"step": 28, "before": 5000, "after": 5000}, {"step": 29, "before": 5000, "after": 5000}, {"step": 30, "before": 5000, "after": 5000}, {"step": 31, "before": 5000, "after": 5000}]`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 91.30766894199769 |
| seed_and_mesh_data_setup | 0.17291938699781895 |
| sampler_cache_setup | 8.144825497991405 |
| trainer_model_and_spectral_setup | 7.820851989992661 |
| controls_provenance_and_final_gpu_wait | 2.7453863350092433 |
| Original-loop setup before initial receipt | 0.19437274400843307 |
| Initial receipt and RGB/VJP gates | 52.89414810700691 |

Synchronized inclusive wall times; nested stages overlap. Do not sum rows. First prepare_knn receipt/setup is excluded. Sampling and scheduler calls are not separately timed. Diagnostic overhead is included in whole-run times; use a separate unprofiled run for performance.

| Stage | Calls | Inclusive wall seconds |
|---|---:|---:|
| camera_raster::project | 8 | 0.0018639539775904268 |
| camera_raster::rasterize | 8 | 0.003502845938783139 |
| camera_raster::decode | 8 | 0.0006104499334469438 |
| camera_raster::fixed_mesh_check | 8 | 0.0016441239567939192 |
| camera_rasterization | 8 | 0.008296484971651807 |
| camera_target_lookup | 8 | 0.00527184599195607 |
| camera_target_lighting | 8 | 0.001777565892552957 |
| prepare_knn | 8 | 0.0035478780046105385 |
| prepare_batch | 8 | 0.0005144069727975875 |
| sample_geometry | 8 | 0.007698981004068628 |
| renderer_preparation | 8 | 0.0023374970187433064 |
| spectral::source_state | 8 | 0.0047069420106709 |
| selector::spectral_pixel_candidates | 8 | 0.024284759012516588 |
| selector::spectral_triangle_union | 8 | 0.004229354060953483 |
| support::triangle_support | 8 | 0.029350985016208142 |
| spectral::triangle_coefficients | 8 | 0.012540639989310876 |
| support::spectral_pixel_tile_setup | 8 | 0.002494840940926224 |
| support::splat_forward | 8 | 0.0029831299907527864 |
| material_lighting | 8 | 0.0010747009655460715 |
| forward_knn | 8 | 0.06765766904572956 |
| compute_loss | 8 | 0.0007988640572875738 |
| density/0/pre_backward_step | 8 | 0.0003921750176232308 |
| density/1/pre_backward_step | 8 | 0.00023916095960885286 |
| backward::triangle_coefficients | 8 | 0.013786968018393964 |
| backward::spectral_source | 8 | 0.001204962027259171 |
| backward | 8 | 0.02702923200558871 |
| density/0/post_backward_step | 8 | 0.0003974970313720405 |
| density/1/post_backward_step | 8 | 0.0002539770503062755 |
| optimizer/0 | 8 | 0.00747769299778156 |
| optimizer/1 | 8 | 0.009127272991463542 |
| reset_knn | 8 | 0.000607709982432425 |

Sample/triangle reuse: `[{"step": 16, "samples": 3343, "unique_triangles": 3170, "singleton_triangles": 2997, "samples_per_triangle": 1.0545741324921136}, {"step": 17, "samples": 4152, "unique_triangles": 3850, "singleton_triangles": 3563, "samples_per_triangle": 1.0784415584415585}, {"step": 18, "samples": 3556, "unique_triangles": 3379, "singleton_triangles": 3207, "samples_per_triangle": 1.0523823616454573}, {"step": 19, "samples": 6568, "unique_triangles": 5059, "singleton_triangles": 3821, "samples_per_triangle": 1.2982802925479344}, {"step": 20, "samples": 3343, "unique_triangles": 3170, "singleton_triangles": 2997, "samples_per_triangle": 1.0545741324921136}, {"step": 21, "samples": 4152, "unique_triangles": 3850, "singleton_triangles": 3563, "samples_per_triangle": 1.0784415584415585}, {"step": 22, "samples": 3556, "unique_triangles": 3379, "singleton_triangles": 3207, "samples_per_triangle": 1.0523823616454573}, {"step": 23, "samples": 6568, "unique_triangles": 5059, "singleton_triangles": 3821, "samples_per_triangle": 1.2982802925479344}]`.

The original loop is inherited. Original optimization policies are required; retired custom HKS policies are not supported. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and original plots when enabled. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
