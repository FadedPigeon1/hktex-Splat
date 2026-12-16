# Original HKTex versus HKS: rasterized camera training

Rasterized camera pixels for both; visibility policy fresh; real screen tiles; no importance pool. Inherited original optimisation loop; native density/optimizers stay original. Requested HKS policies are recorded explicitly. Adaptive sampling and density decisions may diverge after learning diverges. No speedup claim is inferred from these experimental full-training records.

**Stage profiling enabled: diagnostic timings include synchronization overhead.**

HKS fixed sampling-probability cache: `False`; training plots: `False`.

Conservative support pruning requested: `none` (eligible shapes only).

Corner coefficient execution: `parallel`.

Persistent candidate index: `none`; live coefficients are recomputed.

**Approximation experiment:** strict GPU/eager operator checks remain required. Initial target PSNR may be up to 0.5 dB below native. Final quality and speed are unvalidated until measured.

**Kernel-driven Heat-Kernel Splatting:** each kernel splats to every visible triangle within its spectral footprint (Gaussian attenuation >= tau=0.01); no per-pixel KNN. Approximates the all-kernel HKTex field, not native KNN-50; verified against the all-kernel oracle (RGB tol 0.001).

Association: kernel footprint (spectral radius, tau=0.01); legacy selector-merge setting is inactive.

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
GPU/eager implementation checks: `True`; native-field equivalence: `False`.
Approximation accepted: `True`; initial PSNR drop dB: `7.81818031512446e-05`.
Support missing native selected weight fraction: `0.0`.
Native-candidate replay: {"samples": 799, "candidate_ids_equal": true, "native_response_max_abs": 3.1054019927978516e-05, "native_rgb_max_abs": 6.1802566051483154e-06, "native_top_ids_equal": true, "operator_rgb_max_abs": 1.0058283805847168e-07, "operator_contributions": {"ordered_ids_equal": true, "membership_equal": true, "weights_by_source_close": true, "padding_valid": true, "rows_with_different_membership": 0, "max_weight_error_same_membership": 4.887580871582031e-06, "passed": true}, "operator_passed": true}.
Replay/native parameter VJPs all close: `True`.

**Boundary-stop experiment:** `avoid_holes=false` differs from the original default boundary policy. The table records the actual setting for each backend.


Final PSNR uses foreground-sample-weighted MSE across heldout_left, heldout_right. Per-view scores remain in result.json; initial gates and forward latency use the saved first view.

| Metric | Original HKTex | HKS camera pixels |
|---|---:|---:|
| Completed updates | N/A | 120 |
| Final kernel count | N/A | 5000 |
| Original optimise call seconds (includes setup/verification/plots) | N/A | 212.17427997803316 |
| Training interval seconds (see scope) | N/A | 6.897082349983975 |
| Forward-only median seconds (fixed input visibility) | N/A | 0.011735806008800864 |
| Complete process wall seconds | N/A | 679.8956028351095 |
| Worker body seconds (excludes interpreter entry/initial source scan) | N/A | 571.7007756291423 |
| Last sampled-batch loss | N/A | 0.013720441609621048 |
| Held-out deployed camera PSNR dB | N/A | 20.88224317111176 |
| Held-out common native-field PSNR dB | N/A | 20.704172653019945 |
| Peak allocated PyTorch bytes | N/A | 759648768 |
| Peak reserved PyTorch bytes | N/A | 1516240896 |
| Geodesic warning calls | N/A | 0 |
| Geodesic failed-sample events | N/A | 0 |
| Tracer avoid_holes (false = boundary stop) | N/A | False |

## hybrid

Held-out camera quality: `{"native_field": {"mse": 0.00850320666976841, "psnr_db": 20.704172653019945, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.005452140234410763, "psnr_db": 22.634329822123608, "pixels": 4867, "values": 14601}, "heldout_right": {"mse": 0.013695353642106056, "psnr_db": 18.634267488914166, "pixels": 2860, "values": 8580}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh; linear radiance; PSNR reference peak=1", "reference_peak": 1.0}, "trained_backend": {"mse": 0.00816160707927491, "psnr_db": 20.88224317111176, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.005192247685045004, "psnr_db": 22.846445986262932, "pixels": 4867, "values": 14601}, "heldout_right": {"mse": 0.013214709237217903, "psnr_db": 18.789423881933402, "pixels": 2860, "values": 8580}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh; linear radiance; PSNR reference peak=1", "reference_peak": 1.0}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 759648768, "reserved_bytes": 1516240896, "scope": "Training after initial gates, before held-out evaluation/forward latency; PyTorch allocator only"}`.
Density count-change steps (zero-based): `[]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 1024, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `4231920`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 120, "raster_seconds": 0.22154774563387036, "target_seconds": 0.7726225014775991, "raster_calls": 120, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `{"visible_pixels": 5488, "visible_triangles": 3340, "pixels_per_triangle": 1.6431137724550897, "screen_tiles": 256, "scope": "Most recent HKS camera frame; not a whole-run average"}` / `{"backend": "kernel_footprint", "approximate": true, "source_count": 5000, "retained_pairs": 1200514, "visible_faces": 3340, "weight_floor": 0.0, "maximum_face_support": 516, "footprint_radius": 0.15174267998799962, "footprint_tau": 0.01, "dynamic_topology_policy": "fresh_kernel_footprint_each_forward", "support_engine": "kernel_footprint_triangle_balls", "influence_bound": "Gaussian attenuation < tau outside each footprint; no KNN rank cutoff"}`.
Kernel-count trajectory: `[{"step": 0, "before": 5000, "after": 5000}, {"step": 1, "before": 5000, "after": 5000}, {"step": 2, "before": 5000, "after": 5000}, {"step": 3, "before": 5000, "after": 5000}, {"step": 4, "before": 5000, "after": 5000}, {"step": 5, "before": 5000, "after": 5000}, {"step": 6, "before": 5000, "after": 5000}, {"step": 7, "before": 5000, "after": 5000}, {"step": 8, "before": 5000, "after": 5000}, {"step": 9, "before": 5000, "after": 5000}, {"step": 10, "before": 5000, "after": 5000}, {"step": 11, "before": 5000, "after": 5000}, {"step": 12, "before": 5000, "after": 5000}, {"step": 13, "before": 5000, "after": 5000}, {"step": 14, "before": 5000, "after": 5000}, {"step": 15, "before": 5000, "after": 5000}, {"step": 16, "before": 5000, "after": 5000}, {"step": 17, "before": 5000, "after": 5000}, {"step": 18, "before": 5000, "after": 5000}, {"step": 19, "before": 5000, "after": 5000}, {"step": 20, "before": 5000, "after": 5000}, {"step": 21, "before": 5000, "after": 5000}, {"step": 22, "before": 5000, "after": 5000}, {"step": 23, "before": 5000, "after": 5000}, {"step": 24, "before": 5000, "after": 5000}, {"step": 25, "before": 5000, "after": 5000}, {"step": 26, "before": 5000, "after": 5000}, {"step": 27, "before": 5000, "after": 5000}, {"step": 28, "before": 5000, "after": 5000}, {"step": 29, "before": 5000, "after": 5000}, {"step": 30, "before": 5000, "after": 5000}, {"step": 31, "before": 5000, "after": 5000}, {"step": 32, "before": 5000, "after": 5000}, {"step": 33, "before": 5000, "after": 5000}, {"step": 34, "before": 5000, "after": 5000}, {"step": 35, "before": 5000, "after": 5000}, {"step": 36, "before": 5000, "after": 5000}, {"step": 37, "before": 5000, "after": 5000}, {"step": 38, "before": 5000, "after": 5000}, {"step": 39, "before": 5000, "after": 5000}, {"step": 40, "before": 5000, "after": 5000}, {"step": 41, "before": 5000, "after": 5000}, {"step": 42, "before": 5000, "after": 5000}, {"step": 43, "before": 5000, "after": 5000}, {"step": 44, "before": 5000, "after": 5000}, {"step": 45, "before": 5000, "after": 5000}, {"step": 46, "before": 5000, "after": 5000}, {"step": 47, "before": 5000, "after": 5000}, {"step": 48, "before": 5000, "after": 5000}, {"step": 49, "before": 5000, "after": 5000}, {"step": 50, "before": 5000, "after": 5000}, {"step": 51, "before": 5000, "after": 5000}, {"step": 52, "before": 5000, "after": 5000}, {"step": 53, "before": 5000, "after": 5000}, {"step": 54, "before": 5000, "after": 5000}, {"step": 55, "before": 5000, "after": 5000}, {"step": 56, "before": 5000, "after": 5000}, {"step": 57, "before": 5000, "after": 5000}, {"step": 58, "before": 5000, "after": 5000}, {"step": 59, "before": 5000, "after": 5000}, {"step": 60, "before": 5000, "after": 5000}, {"step": 61, "before": 5000, "after": 5000}, {"step": 62, "before": 5000, "after": 5000}, {"step": 63, "before": 5000, "after": 5000}, {"step": 64, "before": 5000, "after": 5000}, {"step": 65, "before": 5000, "after": 5000}, {"step": 66, "before": 5000, "after": 5000}, {"step": 67, "before": 5000, "after": 5000}, {"step": 68, "before": 5000, "after": 5000}, {"step": 69, "before": 5000, "after": 5000}, {"step": 70, "before": 5000, "after": 5000}, {"step": 71, "before": 5000, "after": 5000}, {"step": 72, "before": 5000, "after": 5000}, {"step": 73, "before": 5000, "after": 5000}, {"step": 74, "before": 5000, "after": 5000}, {"step": 75, "before": 5000, "after": 5000}, {"step": 76, "before": 5000, "after": 5000}, {"step": 77, "before": 5000, "after": 5000}, {"step": 78, "before": 5000, "after": 5000}, {"step": 79, "before": 5000, "after": 5000}, {"step": 80, "before": 5000, "after": 5000}, {"step": 81, "before": 5000, "after": 5000}, {"step": 82, "before": 5000, "after": 5000}, {"step": 83, "before": 5000, "after": 5000}, {"step": 84, "before": 5000, "after": 5000}, {"step": 85, "before": 5000, "after": 5000}, {"step": 86, "before": 5000, "after": 5000}, {"step": 87, "before": 5000, "after": 5000}, {"step": 88, "before": 5000, "after": 5000}, {"step": 89, "before": 5000, "after": 5000}, {"step": 90, "before": 5000, "after": 5000}, {"step": 91, "before": 5000, "after": 5000}, {"step": 92, "before": 5000, "after": 5000}, {"step": 93, "before": 5000, "after": 5000}, {"step": 94, "before": 5000, "after": 5000}, {"step": 95, "before": 5000, "after": 5000}, {"step": 96, "before": 5000, "after": 5000}, {"step": 97, "before": 5000, "after": 5000}, {"step": 98, "before": 5000, "after": 5000}, {"step": 99, "before": 5000, "after": 5000}, {"step": 100, "before": 5000, "after": 5000}, {"step": 101, "before": 5000, "after": 5000}, {"step": 102, "before": 5000, "after": 5000}, {"step": 103, "before": 5000, "after": 5000}, {"step": 104, "before": 5000, "after": 5000}, {"step": 105, "before": 5000, "after": 5000}, {"step": 106, "before": 5000, "after": 5000}, {"step": 107, "before": 5000, "after": 5000}, {"step": 108, "before": 5000, "after": 5000}, {"step": 109, "before": 5000, "after": 5000}, {"step": 110, "before": 5000, "after": 5000}, {"step": 111, "before": 5000, "after": 5000}, {"step": 112, "before": 5000, "after": 5000}, {"step": 113, "before": 5000, "after": 5000}, {"step": 114, "before": 5000, "after": 5000}, {"step": 115, "before": 5000, "after": 5000}, {"step": 116, "before": 5000, "after": 5000}, {"step": 117, "before": 5000, "after": 5000}, {"step": 118, "before": 5000, "after": 5000}, {"step": 119, "before": 5000, "after": 5000}]`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 279.3961974240374 |
| seed_and_mesh_data_setup | 1.41388498689048 |
| sampler_cache_setup | 10.05660498002544 |
| trainer_model_and_spectral_setup | 59.182882726192474 |
| controls_provenance_and_final_gpu_wait | 2.189592468785122 |
| Original-loop setup before initial receipt | 3.811416953103617 |
| Initial receipt and RGB/VJP gates | 201.46569875604473 |

Synchronized inclusive wall times; nested stages overlap. Do not sum rows. First prepare_knn receipt/setup is excluded. Sampling and scheduler calls are not separately timed. Diagnostic overhead is included in whole-run times; use a separate unprofiled run for performance.

| Stage | Calls | Inclusive wall seconds |
|---|---:|---:|
| camera_raster::project | 60 | 0.014169951900839806 |
| camera_raster::rasterize | 60 | 0.017741688061505556 |
| camera_raster::decode | 60 | 0.004180636024102569 |
| camera_raster::fixed_mesh_check | 60 | 0.009992911713197827 |
| camera_rasterization | 60 | 0.050827761413529515 |
| camera_target_lookup | 60 | 0.037145521491765976 |
| camera_target_lighting | 60 | 0.012180354911834002 |
| prepare_knn | 60 | 0.02517736074514687 |
| prepare_batch | 60 | 0.003805970773100853 |
| sample_geometry | 60 | 0.056931904749944806 |
| renderer_preparation | 60 | 0.015554544515907764 |
| spectral::source_state | 60 | 0.028587446780875325 |
| selector::footprint_kernel_triangles | 60 | 0.08260994800366461 |
| selector::footprint_triangle_csr | 60 | 0.016549710417166352 |
| support::triangle_support | 60 | 0.10860069119371474 |
| spectral::triangle_coefficients | 60 | 0.33461765944957733 |
| support::kernel_triangle_tile_queue | 60 | 0.04483628086745739 |
| support::splat_forward | 60 | 0.10154773970134556 |
| material_lighting | 60 | 0.007762075401842594 |
| forward_knn | 60 | 0.7310138139873743 |
| compute_loss | 60 | 0.0060048773884773254 |
| density/0/pre_backward_step | 60 | 0.0028844461776316166 |
| density/1/pre_backward_step | 60 | 0.0017721205949783325 |
| backward::triangle_coefficients | 60 | 0.10027280496433377 |
| backward::spectral_source | 60 | 0.008065362693741918 |
| backward | 60 | 0.2113662592601031 |
| density/0/post_backward_step | 60 | 0.002905282424762845 |
| density/1/post_backward_step | 60 | 0.001972548896446824 |
| optimizer/0 | 60 | 0.05385964410379529 |
| optimizer/1 | 60 | 0.06385888392105699 |
| reset_knn | 60 | 0.00429773866198957 |

Sample/triangle reuse: `[{"step": 40, "samples": 3192, "unique_triangles": 2644, "singleton_triangles": 2178, "samples_per_triangle": 1.2072617246596067}, {"step": 41, "samples": 4939, "unique_triangles": 3440, "singleton_triangles": 2404, "samples_per_triangle": 1.4357558139534883}, {"step": 42, "samples": 3111, "unique_triangles": 2553, "singleton_triangles": 2104, "samples_per_triangle": 1.2185663924794359}, {"step": 43, "samples": 5488, "unique_triangles": 3340, "singleton_triangles": 2084, "samples_per_triangle": 1.6431137724550897}, {"step": 44, "samples": 3192, "unique_triangles": 2644, "singleton_triangles": 2178, "samples_per_triangle": 1.2072617246596067}, {"step": 45, "samples": 4939, "unique_triangles": 3440, "singleton_triangles": 2404, "samples_per_triangle": 1.4357558139534883}, {"step": 46, "samples": 3111, "unique_triangles": 2553, "singleton_triangles": 2104, "samples_per_triangle": 1.2185663924794359}, {"step": 47, "samples": 5488, "unique_triangles": 3340, "singleton_triangles": 2084, "samples_per_triangle": 1.6431137724550897}, {"step": 48, "samples": 3192, "unique_triangles": 2644, "singleton_triangles": 2178, "samples_per_triangle": 1.2072617246596067}, {"step": 49, "samples": 4939, "unique_triangles": 3440, "singleton_triangles": 2404, "samples_per_triangle": 1.4357558139534883}, {"step": 50, "samples": 3111, "unique_triangles": 2553, "singleton_triangles": 2104, "samples_per_triangle": 1.2185663924794359}, {"step": 51, "samples": 5488, "unique_triangles": 3340, "singleton_triangles": 2084, "samples_per_triangle": 1.6431137724550897}, {"step": 52, "samples": 3192, "unique_triangles": 2644, "singleton_triangles": 2178, "samples_per_triangle": 1.2072617246596067}, {"step": 53, "samples": 4939, "unique_triangles": 3440, "singleton_triangles": 2404, "samples_per_triangle": 1.4357558139534883}, {"step": 54, "samples": 3111, "unique_triangles": 2553, "singleton_triangles": 2104, "samples_per_triangle": 1.2185663924794359}, {"step": 55, "samples": 5488, "unique_triangles": 3340, "singleton_triangles": 2084, "samples_per_triangle": 1.6431137724550897}, {"step": 56, "samples": 3192, "unique_triangles": 2644, "singleton_triangles": 2178, "samples_per_triangle": 1.2072617246596067}, {"step": 57, "samples": 4939, "unique_triangles": 3440, "singleton_triangles": 2404, "samples_per_triangle": 1.4357558139534883}, {"step": 58, "samples": 3111, "unique_triangles": 2553, "singleton_triangles": 2104, "samples_per_triangle": 1.2185663924794359}, {"step": 59, "samples": 5488, "unique_triangles": 3340, "singleton_triangles": 2084, "samples_per_triangle": 1.6431137724550897}, {"step": 60, "samples": 3192, "unique_triangles": 2644, "singleton_triangles": 2178, "samples_per_triangle": 1.2072617246596067}, {"step": 61, "samples": 4939, "unique_triangles": 3440, "singleton_triangles": 2404, "samples_per_triangle": 1.4357558139534883}, {"step": 62, "samples": 3111, "unique_triangles": 2553, "singleton_triangles": 2104, "samples_per_triangle": 1.2185663924794359}, {"step": 63, "samples": 5488, "unique_triangles": 3340, "singleton_triangles": 2084, "samples_per_triangle": 1.6431137724550897}, {"step": 64, "samples": 3192, "unique_triangles": 2644, "singleton_triangles": 2178, "samples_per_triangle": 1.2072617246596067}, {"step": 65, "samples": 4939, "unique_triangles": 3440, "singleton_triangles": 2404, "samples_per_triangle": 1.4357558139534883}, {"step": 66, "samples": 3111, "unique_triangles": 2553, "singleton_triangles": 2104, "samples_per_triangle": 1.2185663924794359}, {"step": 67, "samples": 5488, "unique_triangles": 3340, "singleton_triangles": 2084, "samples_per_triangle": 1.6431137724550897}, {"step": 68, "samples": 3192, "unique_triangles": 2644, "singleton_triangles": 2178, "samples_per_triangle": 1.2072617246596067}, {"step": 69, "samples": 4939, "unique_triangles": 3440, "singleton_triangles": 2404, "samples_per_triangle": 1.4357558139534883}, {"step": 70, "samples": 3111, "unique_triangles": 2553, "singleton_triangles": 2104, "samples_per_triangle": 1.2185663924794359}, {"step": 71, "samples": 5488, "unique_triangles": 3340, "singleton_triangles": 2084, "samples_per_triangle": 1.6431137724550897}, {"step": 72, "samples": 3192, "unique_triangles": 2644, "singleton_triangles": 2178, "samples_per_triangle": 1.2072617246596067}, {"step": 73, "samples": 4939, "unique_triangles": 3440, "singleton_triangles": 2404, "samples_per_triangle": 1.4357558139534883}, {"step": 74, "samples": 3111, "unique_triangles": 2553, "singleton_triangles": 2104, "samples_per_triangle": 1.2185663924794359}, {"step": 75, "samples": 5488, "unique_triangles": 3340, "singleton_triangles": 2084, "samples_per_triangle": 1.6431137724550897}, {"step": 76, "samples": 3192, "unique_triangles": 2644, "singleton_triangles": 2178, "samples_per_triangle": 1.2072617246596067}, {"step": 77, "samples": 4939, "unique_triangles": 3440, "singleton_triangles": 2404, "samples_per_triangle": 1.4357558139534883}, {"step": 78, "samples": 3111, "unique_triangles": 2553, "singleton_triangles": 2104, "samples_per_triangle": 1.2185663924794359}, {"step": 79, "samples": 5488, "unique_triangles": 3340, "singleton_triangles": 2084, "samples_per_triangle": 1.6431137724550897}, {"step": 80, "samples": 3192, "unique_triangles": 2644, "singleton_triangles": 2178, "samples_per_triangle": 1.2072617246596067}, {"step": 81, "samples": 4939, "unique_triangles": 3440, "singleton_triangles": 2404, "samples_per_triangle": 1.4357558139534883}, {"step": 82, "samples": 3111, "unique_triangles": 2553, "singleton_triangles": 2104, "samples_per_triangle": 1.2185663924794359}, {"step": 83, "samples": 5488, "unique_triangles": 3340, "singleton_triangles": 2084, "samples_per_triangle": 1.6431137724550897}, {"step": 84, "samples": 3192, "unique_triangles": 2644, "singleton_triangles": 2178, "samples_per_triangle": 1.2072617246596067}, {"step": 85, "samples": 4939, "unique_triangles": 3440, "singleton_triangles": 2404, "samples_per_triangle": 1.4357558139534883}, {"step": 86, "samples": 3111, "unique_triangles": 2553, "singleton_triangles": 2104, "samples_per_triangle": 1.2185663924794359}, {"step": 87, "samples": 5488, "unique_triangles": 3340, "singleton_triangles": 2084, "samples_per_triangle": 1.6431137724550897}, {"step": 88, "samples": 3192, "unique_triangles": 2644, "singleton_triangles": 2178, "samples_per_triangle": 1.2072617246596067}, {"step": 89, "samples": 4939, "unique_triangles": 3440, "singleton_triangles": 2404, "samples_per_triangle": 1.4357558139534883}, {"step": 90, "samples": 3111, "unique_triangles": 2553, "singleton_triangles": 2104, "samples_per_triangle": 1.2185663924794359}, {"step": 91, "samples": 5488, "unique_triangles": 3340, "singleton_triangles": 2084, "samples_per_triangle": 1.6431137724550897}, {"step": 92, "samples": 3192, "unique_triangles": 2644, "singleton_triangles": 2178, "samples_per_triangle": 1.2072617246596067}, {"step": 93, "samples": 4939, "unique_triangles": 3440, "singleton_triangles": 2404, "samples_per_triangle": 1.4357558139534883}, {"step": 94, "samples": 3111, "unique_triangles": 2553, "singleton_triangles": 2104, "samples_per_triangle": 1.2185663924794359}, {"step": 95, "samples": 5488, "unique_triangles": 3340, "singleton_triangles": 2084, "samples_per_triangle": 1.6431137724550897}, {"step": 96, "samples": 3192, "unique_triangles": 2644, "singleton_triangles": 2178, "samples_per_triangle": 1.2072617246596067}, {"step": 97, "samples": 4939, "unique_triangles": 3440, "singleton_triangles": 2404, "samples_per_triangle": 1.4357558139534883}, {"step": 98, "samples": 3111, "unique_triangles": 2553, "singleton_triangles": 2104, "samples_per_triangle": 1.2185663924794359}, {"step": 99, "samples": 5488, "unique_triangles": 3340, "singleton_triangles": 2084, "samples_per_triangle": 1.6431137724550897}]`.

The original loop is inherited. Original optimization policies are required; retired custom HKS policies are not supported. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and original plots when enabled. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
