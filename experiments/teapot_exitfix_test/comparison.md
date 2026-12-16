# Original HKTex versus HKS: rasterized camera training

Rasterized camera pixels for both; visibility policy fresh; real screen tiles; no importance pool. Inherited original optimisation loop; native density/optimizers stay original. Requested HKS policies are recorded explicitly. Adaptive sampling and density decisions may diverge after learning diverges. No speedup claim is inferred from these experimental full-training records.

HKS fixed sampling-probability cache: `False`; training plots: `False`.

Conservative support pruning requested: `none` (eligible shapes only).

Corner coefficient execution: `shared`.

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
Native-candidate replay: {"samples": 799, "candidate_ids_equal": true, "native_response_max_abs": 3.11732292175293e-05, "native_rgb_max_abs": 6.1802566051483154e-06, "native_top_ids_equal": true, "operator_rgb_max_abs": 1.043081283569336e-07, "operator_contributions": {"ordered_ids_equal": true, "membership_equal": true, "weights_by_source_close": true, "padding_valid": true, "rows_with_different_membership": 0, "max_weight_error_same_membership": 4.887580871582031e-06, "passed": true}, "operator_passed": true}.
Replay/native parameter VJPs all close: `True`.

**Boundary-stop experiment:** `avoid_holes=false` differs from the original default boundary policy. The table records the actual setting for each backend.


Final PSNR uses foreground-sample-weighted MSE across heldout_left, heldout_right. Per-view scores remain in result.json; initial gates and forward latency use the saved first view.

| Metric | Original HKTex | HKS camera pixels |
|---|---:|---:|
| Completed updates | N/A | 50 |
| Final kernel count | N/A | 5000 |
| Original optimise call seconds (includes setup/verification/plots) | N/A | 65.89410537295043 |
| Training interval seconds (see scope) | N/A | 3.7934751010034233 |
| Forward-only median seconds (fixed input visibility) | N/A | 0.007844840874895453 |
| Complete process wall seconds | N/A | 310.16536311013624 |
| Worker body seconds (excludes interpreter entry/initial source scan) | N/A | 296.3535335229244 |
| Last sampled-batch loss | N/A | 0.20695777237415314 |
| Held-out deployed camera PSNR dB | N/A | 11.484923437390904 |
| Held-out common native-field PSNR dB | N/A | 11.450693898260738 |
| Peak allocated PyTorch bytes | N/A | 773490176 |
| Peak reserved PyTorch bytes | N/A | 1505755136 |
| Geodesic warning calls | N/A | 0 |
| Geodesic failed-sample events | N/A | 0 |
| Tracer avoid_holes (false = boundary stop) | N/A | False |

## hybrid

Held-out camera quality: `{"native_field": {"mse": 0.07160289968388409, "psnr_db": 11.450693898260738, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.05052602291107178, "psnr_db": 12.96484885330976, "pixels": 4867, "values": 14601}, "heldout_right": {"mse": 0.10747043788433075, "psnr_db": 9.687109816025671, "pixels": 2860, "values": 8580}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh; linear radiance; PSNR reference peak=1", "reference_peak": 1.0}, "trained_backend": {"mse": 0.07104076938063651, "psnr_db": 11.484923437390904, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.050171222537755966, "psnr_db": 12.995453162548383, "pixels": 4867, "values": 14601}, "heldout_right": {"mse": 0.10655548423528671, "psnr_db": 9.72424192952797, "pixels": 2860, "values": 8580}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh; linear radiance; PSNR reference peak=1", "reference_peak": 1.0}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 773490176, "reserved_bytes": 1505755136, "scope": "Training after initial gates, before held-out evaluation/forward latency; PyTorch allocator only"}`.
Density count-change steps (zero-based): `[]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 1024, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `4231920`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 50, "raster_seconds": 0.03040556376799941, "target_seconds": 0.2075354519765824, "raster_calls": 50, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `{"visible_pixels": 4939, "visible_triangles": 3440, "pixels_per_triangle": 1.4357558139534883, "screen_tiles": 256, "scope": "Most recent HKS camera frame; not a whole-run average"}` / `{"backend": "kernel_footprint", "approximate": true, "source_count": 5000, "retained_pairs": 1195535, "visible_faces": 3440, "weight_floor": 0.0, "maximum_face_support": 518, "footprint_radius": 0.15174267998799962, "footprint_tau": 0.01, "dynamic_topology_policy": "fresh_kernel_footprint_each_forward", "support_engine": "kernel_footprint_triangle_balls", "influence_bound": "Gaussian attenuation < tau outside each footprint; no KNN rank cutoff"}`.
Kernel-count trajectory: `[{"step": 0, "before": 5000, "after": 5000}, {"step": 1, "before": 5000, "after": 5000}, {"step": 2, "before": 5000, "after": 5000}, {"step": 3, "before": 5000, "after": 5000}, {"step": 4, "before": 5000, "after": 5000}, {"step": 5, "before": 5000, "after": 5000}, {"step": 6, "before": 5000, "after": 5000}, {"step": 7, "before": 5000, "after": 5000}, {"step": 8, "before": 5000, "after": 5000}, {"step": 9, "before": 5000, "after": 5000}, {"step": 10, "before": 5000, "after": 5000}, {"step": 11, "before": 5000, "after": 5000}, {"step": 12, "before": 5000, "after": 5000}, {"step": 13, "before": 5000, "after": 5000}, {"step": 14, "before": 5000, "after": 5000}, {"step": 15, "before": 5000, "after": 5000}, {"step": 16, "before": 5000, "after": 5000}, {"step": 17, "before": 5000, "after": 5000}, {"step": 18, "before": 5000, "after": 5000}, {"step": 19, "before": 5000, "after": 5000}, {"step": 20, "before": 5000, "after": 5000}, {"step": 21, "before": 5000, "after": 5000}, {"step": 22, "before": 5000, "after": 5000}, {"step": 23, "before": 5000, "after": 5000}, {"step": 24, "before": 5000, "after": 5000}, {"step": 25, "before": 5000, "after": 5000}, {"step": 26, "before": 5000, "after": 5000}, {"step": 27, "before": 5000, "after": 5000}, {"step": 28, "before": 5000, "after": 5000}, {"step": 29, "before": 5000, "after": 5000}, {"step": 30, "before": 5000, "after": 5000}, {"step": 31, "before": 5000, "after": 5000}, {"step": 32, "before": 5000, "after": 5000}, {"step": 33, "before": 5000, "after": 5000}, {"step": 34, "before": 5000, "after": 5000}, {"step": 35, "before": 5000, "after": 5000}, {"step": 36, "before": 5000, "after": 5000}, {"step": 37, "before": 5000, "after": 5000}, {"step": 38, "before": 5000, "after": 5000}, {"step": 39, "before": 5000, "after": 5000}, {"step": 40, "before": 5000, "after": 5000}, {"step": 41, "before": 5000, "after": 5000}, {"step": 42, "before": 5000, "after": 5000}, {"step": 43, "before": 5000, "after": 5000}, {"step": 44, "before": 5000, "after": 5000}, {"step": 45, "before": 5000, "after": 5000}, {"step": 46, "before": 5000, "after": 5000}, {"step": 47, "before": 5000, "after": 5000}, {"step": 48, "before": 5000, "after": 5000}, {"step": 49, "before": 5000, "after": 5000}]`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 213.20980766997673 |
| seed_and_mesh_data_setup | 0.31715012807399035 |
| sampler_cache_setup | 4.101015640888363 |
| trainer_model_and_spectral_setup | 7.302714649122208 |
| controls_provenance_and_final_gpu_wait | 1.3238484458997846 |
| Original-loop setup before initial receipt | 0.24270252091810107 |
| Initial receipt and RGB/VJP gates | 61.85783304506913 |

The original loop is inherited. Original optimization policies are required; retired custom HKS policies are not supported. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and original plots when enabled. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
