# Original HKTex versus HKS: rasterized camera training

Rasterized camera pixels for both; visibility policy fresh; real screen tiles; no importance pool. Inherited original optimisation loop; native density/optimizers stay original. Requested HKS policies are recorded explicitly. Adaptive sampling and density decisions may diverge after learning diverges. No speedup claim is inferred from these experimental full-training records.

HKS fixed sampling-probability cache: `False`; training plots: `False`.

Conservative support pruning requested: `none` (eligible shapes only).

Corner coefficient execution: `parallel`.

Persistent candidate index: `none`; live coefficients are recomputed.

**Approximation experiment:** strict GPU/eager operator checks remain required. Initial target PSNR may be up to 0.5 dB below native. Final quality and speed are unvalidated until measured.

**Kernel-driven Heat-Kernel Splatting:** each kernel splats to every visible triangle within its spectral footprint (Gaussian attenuation >= tau=0.0001); no per-pixel KNN. Approximates the all-kernel HKTex field, not native KNN-50; verified against the all-kernel oracle (RGB tol 0.001).

Association: kernel footprint (spectral radius, tau=0.0001); legacy selector-merge setting is inactive.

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
| Completed updates | N/A | 200 |
| Final kernel count | N/A | 5000 |
| Original optimise call seconds (includes setup/verification/plots) | N/A | 332.9873108409811 |
| Training interval seconds (see scope) | N/A | 67.14704535389319 |
| Forward-only median seconds (fixed input visibility) | N/A | 0.03116806084290147 |
| Complete process wall seconds | N/A | 924.6011327460874 |
| Worker body seconds (excludes interpreter entry/initial source scan) | N/A | 723.5742917829193 |
| Last sampled-batch loss | N/A | 0.005505689885467291 |
| Held-out deployed camera PSNR dB | N/A | 24.218619399370667 |
| Held-out common native-field PSNR dB | N/A | 24.020406241855024 |
| Peak allocated PyTorch bytes | N/A | 1432571392 |
| Peak reserved PyTorch bytes | N/A | 3384803328 |
| Geodesic warning calls | N/A | 0 |
| Geodesic failed-sample events | N/A | 0 |
| Tracer avoid_holes (false = boundary stop) | N/A | False |

## hybrid

Held-out camera quality: `{"native_field": {"mse": 0.003962409678865641, "psnr_db": 24.020406241855024, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.0020229562651365995, "psnr_db": 26.940135062628862, "pixels": 4867, "values": 14601}, "heldout_right": {"mse": 0.0072628711350262165, "psnr_db": 21.388916614483414, "pixels": 2860, "values": 8580}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh; linear radiance; PSNR reference peak=1", "reference_peak": 1.0}, "trained_backend": {"mse": 0.00378562908862989, "psnr_db": 24.218619399370667, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.001912405015900731, "psnr_db": 27.18420125897001, "pixels": 4867, "values": 14601}, "heldout_right": {"mse": 0.006973384879529476, "psnr_db": 21.565563642740706, "pixels": 2860, "values": 8580}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh; linear radiance; PSNR reference peak=1", "reference_peak": 1.0}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 1432571392, "reserved_bytes": 3384803328, "scope": "Training after initial gates, before held-out evaluation/forward latency; PyTorch allocator only"}`.
Density count-change steps (zero-based): `[]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 1024, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `4231920`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 200, "raster_seconds": 0.40728731849230826, "target_seconds": 1.3286448284052312, "raster_calls": 200, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `{"visible_pixels": 5488, "visible_triangles": 3340, "pixels_per_triangle": 1.6431137724550897, "screen_tiles": 256, "scope": "Most recent HKS camera frame; not a whole-run average"}` / `{"backend": "kernel_footprint", "approximate": true, "source_count": 5000, "distance_pairs": 2737505, "retained_pairs": 280529, "weight_floor": 1e-06, "visible_faces": 3340, "maximum_face_support": 124, "footprint_radius": 0.2145965793294034, "footprint_tau": 0.0001, "dynamic_topology_policy": "fresh_kernel_footprint_each_forward", "support_engine": "kernel_footprint_triangle_balls", "influence_bound": "Gaussian attenuation < tau outside each footprint; filtered weight bound < floor pruned per face; no KNN rank cutoff"}`.
Kernel-count trajectory: `[{"step": 0, "before": 5000, "after": 5000}, {"step": 1, "before": 5000, "after": 5000}, {"step": 2, "before": 5000, "after": 5000}, {"step": 3, "before": 5000, "after": 5000}, {"step": 4, "before": 5000, "after": 5000}, {"step": 5, "before": 5000, "after": 5000}, {"step": 6, "before": 5000, "after": 5000}, {"step": 7, "before": 5000, "after": 5000}, {"step": 8, "before": 5000, "after": 5000}, {"step": 9, "before": 5000, "after": 5000}, {"step": 10, "before": 5000, "after": 5000}, {"step": 11, "before": 5000, "after": 5000}, {"step": 12, "before": 5000, "after": 5000}, {"step": 13, "before": 5000, "after": 5000}, {"step": 14, "before": 5000, "after": 5000}, {"step": 15, "before": 5000, "after": 5000}, {"step": 16, "before": 5000, "after": 5000}, {"step": 17, "before": 5000, "after": 5000}, {"step": 18, "before": 5000, "after": 5000}, {"step": 19, "before": 5000, "after": 5000}, {"step": 20, "before": 5000, "after": 5000}, {"step": 21, "before": 5000, "after": 5000}, {"step": 22, "before": 5000, "after": 5000}, {"step": 23, "before": 5000, "after": 5000}, {"step": 24, "before": 5000, "after": 5000}, {"step": 25, "before": 5000, "after": 5000}, {"step": 26, "before": 5000, "after": 5000}, {"step": 27, "before": 5000, "after": 5000}, {"step": 28, "before": 5000, "after": 5000}, {"step": 29, "before": 5000, "after": 5000}, {"step": 30, "before": 5000, "after": 5000}, {"step": 31, "before": 5000, "after": 5000}, {"step": 32, "before": 5000, "after": 5000}, {"step": 33, "before": 5000, "after": 5000}, {"step": 34, "before": 5000, "after": 5000}, {"step": 35, "before": 5000, "after": 5000}, {"step": 36, "before": 5000, "after": 5000}, {"step": 37, "before": 5000, "after": 5000}, {"step": 38, "before": 5000, "after": 5000}, {"step": 39, "before": 5000, "after": 5000}, {"step": 40, "before": 5000, "after": 5000}, {"step": 41, "before": 5000, "after": 5000}, {"step": 42, "before": 5000, "after": 5000}, {"step": 43, "before": 5000, "after": 5000}, {"step": 44, "before": 5000, "after": 5000}, {"step": 45, "before": 5000, "after": 5000}, {"step": 46, "before": 5000, "after": 5000}, {"step": 47, "before": 5000, "after": 5000}, {"step": 48, "before": 5000, "after": 5000}, {"step": 49, "before": 5000, "after": 5000}, {"step": 50, "before": 5000, "after": 5000}, {"step": 51, "before": 5000, "after": 5000}, {"step": 52, "before": 5000, "after": 5000}, {"step": 53, "before": 5000, "after": 5000}, {"step": 54, "before": 5000, "after": 5000}, {"step": 55, "before": 5000, "after": 5000}, {"step": 56, "before": 5000, "after": 5000}, {"step": 57, "before": 5000, "after": 5000}, {"step": 58, "before": 5000, "after": 5000}, {"step": 59, "before": 5000, "after": 5000}, {"step": 60, "before": 5000, "after": 5000}, {"step": 61, "before": 5000, "after": 5000}, {"step": 62, "before": 5000, "after": 5000}, {"step": 63, "before": 5000, "after": 5000}, {"step": 64, "before": 5000, "after": 5000}, {"step": 65, "before": 5000, "after": 5000}, {"step": 66, "before": 5000, "after": 5000}, {"step": 67, "before": 5000, "after": 5000}, {"step": 68, "before": 5000, "after": 5000}, {"step": 69, "before": 5000, "after": 5000}, {"step": 70, "before": 5000, "after": 5000}, {"step": 71, "before": 5000, "after": 5000}, {"step": 72, "before": 5000, "after": 5000}, {"step": 73, "before": 5000, "after": 5000}, {"step": 74, "before": 5000, "after": 5000}, {"step": 75, "before": 5000, "after": 5000}, {"step": 76, "before": 5000, "after": 5000}, {"step": 77, "before": 5000, "after": 5000}, {"step": 78, "before": 5000, "after": 5000}, {"step": 79, "before": 5000, "after": 5000}, {"step": 80, "before": 5000, "after": 5000}, {"step": 81, "before": 5000, "after": 5000}, {"step": 82, "before": 5000, "after": 5000}, {"step": 83, "before": 5000, "after": 5000}, {"step": 84, "before": 5000, "after": 5000}, {"step": 85, "before": 5000, "after": 5000}, {"step": 86, "before": 5000, "after": 5000}, {"step": 87, "before": 5000, "after": 5000}, {"step": 88, "before": 5000, "after": 5000}, {"step": 89, "before": 5000, "after": 5000}, {"step": 90, "before": 5000, "after": 5000}, {"step": 91, "before": 5000, "after": 5000}, {"step": 92, "before": 5000, "after": 5000}, {"step": 93, "before": 5000, "after": 5000}, {"step": 94, "before": 5000, "after": 5000}, {"step": 95, "before": 5000, "after": 5000}, {"step": 96, "before": 5000, "after": 5000}, {"step": 97, "before": 5000, "after": 5000}, {"step": 98, "before": 5000, "after": 5000}, {"step": 99, "before": 5000, "after": 5000}, {"step": 100, "before": 5000, "after": 5000}, {"step": 101, "before": 5000, "after": 5000}, {"step": 102, "before": 5000, "after": 5000}, {"step": 103, "before": 5000, "after": 5000}, {"step": 104, "before": 5000, "after": 5000}, {"step": 105, "before": 5000, "after": 5000}, {"step": 106, "before": 5000, "after": 5000}, {"step": 107, "before": 5000, "after": 5000}, {"step": 108, "before": 5000, "after": 5000}, {"step": 109, "before": 5000, "after": 5000}, {"step": 110, "before": 5000, "after": 5000}, {"step": 111, "before": 5000, "after": 5000}, {"step": 112, "before": 5000, "after": 5000}, {"step": 113, "before": 5000, "after": 5000}, {"step": 114, "before": 5000, "after": 5000}, {"step": 115, "before": 5000, "after": 5000}, {"step": 116, "before": 5000, "after": 5000}, {"step": 117, "before": 5000, "after": 5000}, {"step": 118, "before": 5000, "after": 5000}, {"step": 119, "before": 5000, "after": 5000}, {"step": 120, "before": 5000, "after": 5000}, {"step": 121, "before": 5000, "after": 5000}, {"step": 122, "before": 5000, "after": 5000}, {"step": 123, "before": 5000, "after": 5000}, {"step": 124, "before": 5000, "after": 5000}, {"step": 125, "before": 5000, "after": 5000}, {"step": 126, "before": 5000, "after": 5000}, {"step": 127, "before": 5000, "after": 5000}, {"step": 128, "before": 5000, "after": 5000}, {"step": 129, "before": 5000, "after": 5000}, {"step": 130, "before": 5000, "after": 5000}, {"step": 131, "before": 5000, "after": 5000}, {"step": 132, "before": 5000, "after": 5000}, {"step": 133, "before": 5000, "after": 5000}, {"step": 134, "before": 5000, "after": 5000}, {"step": 135, "before": 5000, "after": 5000}, {"step": 136, "before": 5000, "after": 5000}, {"step": 137, "before": 5000, "after": 5000}, {"step": 138, "before": 5000, "after": 5000}, {"step": 139, "before": 5000, "after": 5000}, {"step": 140, "before": 5000, "after": 5000}, {"step": 141, "before": 5000, "after": 5000}, {"step": 142, "before": 5000, "after": 5000}, {"step": 143, "before": 5000, "after": 5000}, {"step": 144, "before": 5000, "after": 5000}, {"step": 145, "before": 5000, "after": 5000}, {"step": 146, "before": 5000, "after": 5000}, {"step": 147, "before": 5000, "after": 5000}, {"step": 148, "before": 5000, "after": 5000}, {"step": 149, "before": 5000, "after": 5000}, {"step": 150, "before": 5000, "after": 5000}, {"step": 151, "before": 5000, "after": 5000}, {"step": 152, "before": 5000, "after": 5000}, {"step": 153, "before": 5000, "after": 5000}, {"step": 154, "before": 5000, "after": 5000}, {"step": 155, "before": 5000, "after": 5000}, {"step": 156, "before": 5000, "after": 5000}, {"step": 157, "before": 5000, "after": 5000}, {"step": 158, "before": 5000, "after": 5000}, {"step": 159, "before": 5000, "after": 5000}, {"step": 160, "before": 5000, "after": 5000}, {"step": 161, "before": 5000, "after": 5000}, {"step": 162, "before": 5000, "after": 5000}, {"step": 163, "before": 5000, "after": 5000}, {"step": 164, "before": 5000, "after": 5000}, {"step": 165, "before": 5000, "after": 5000}, {"step": 166, "before": 5000, "after": 5000}, {"step": 167, "before": 5000, "after": 5000}, {"step": 168, "before": 5000, "after": 5000}, {"step": 169, "before": 5000, "after": 5000}, {"step": 170, "before": 5000, "after": 5000}, {"step": 171, "before": 5000, "after": 5000}, {"step": 172, "before": 5000, "after": 5000}, {"step": 173, "before": 5000, "after": 5000}, {"step": 174, "before": 5000, "after": 5000}, {"step": 175, "before": 5000, "after": 5000}, {"step": 176, "before": 5000, "after": 5000}, {"step": 177, "before": 5000, "after": 5000}, {"step": 178, "before": 5000, "after": 5000}, {"step": 179, "before": 5000, "after": 5000}, {"step": 180, "before": 5000, "after": 5000}, {"step": 181, "before": 5000, "after": 5000}, {"step": 182, "before": 5000, "after": 5000}, {"step": 183, "before": 5000, "after": 5000}, {"step": 184, "before": 5000, "after": 5000}, {"step": 185, "before": 5000, "after": 5000}, {"step": 186, "before": 5000, "after": 5000}, {"step": 187, "before": 5000, "after": 5000}, {"step": 188, "before": 5000, "after": 5000}, {"step": 189, "before": 5000, "after": 5000}, {"step": 190, "before": 5000, "after": 5000}, {"step": 191, "before": 5000, "after": 5000}, {"step": 192, "before": 5000, "after": 5000}, {"step": 193, "before": 5000, "after": 5000}, {"step": 194, "before": 5000, "after": 5000}, {"step": 195, "before": 5000, "after": 5000}, {"step": 196, "before": 5000, "after": 5000}, {"step": 197, "before": 5000, "after": 5000}, {"step": 198, "before": 5000, "after": 5000}, {"step": 199, "before": 5000, "after": 5000}]`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 279.2315536439419 |
| seed_and_mesh_data_setup | 1.684987551998347 |
| sampler_cache_setup | 15.342063181102276 |
| trainer_model_and_spectral_setup | 66.63773309695534 |
| controls_provenance_and_final_gpu_wait | 2.2292781029827893 |
| Original-loop setup before initial receipt | 2.2569205248728395 |
| Initial receipt and RGB/VJP gates | 263.58328646910377 |

The original loop is inherited. Original optimization policies are required; retired custom HKS policies are not supported. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and original plots when enabled. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
