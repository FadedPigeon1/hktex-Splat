# Original HKTex versus HKS: rasterized camera training

Rasterized camera pixels for both; visibility policy fresh; real screen tiles; no importance pool. Inherited original optimisation loop; native density/optimizers stay original. Requested HKS policies are recorded explicitly. Adaptive sampling and density decisions may diverge after learning diverges. No speedup claim is inferred from these experimental full-training records.

HKS fixed sampling-probability cache: `False`; training plots: `False`.

Conservative support pruning requested: `none` (eligible shapes only).

Corner coefficient execution: `parallel`.

Persistent candidate index: `none`; live coefficients are recomputed.

**Approximation experiment:** strict GPU/eager operator checks remain required. Initial target PSNR may be up to 0.5 dB below native. Final quality and speed are unvalidated until measured.

**Approximate kernel-centric HKS:** source-seeded edge-hop support, 16 hops; strict native-field validation required.

Association: kernel-seeded mesh-edge graph; legacy selector-merge setting is inactive.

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
Approximation accepted: `True`; initial PSNR drop dB: `-2.334845174522677e-06`.
Graph support missing native selected weight fraction: `0.0`.
Native-candidate replay: {"samples": 94, "candidate_ids_equal": true, "native_response_max_abs": 8.52346420288086e-06, "native_rgb_max_abs": 1.265108585357666e-05, "native_top_ids_equal": true, "operator_rgb_max_abs": 7.599592208862305e-07, "operator_contributions": {"ordered_ids_equal": true, "membership_equal": true, "weights_by_source_close": true, "padding_valid": true, "rows_with_different_membership": 0, "max_weight_error_same_membership": 2.3245811462402344e-06, "passed": true}, "operator_passed": true}.
Replay/native parameter VJPs all close: `True`.

**Boundary-stop experiment:** `avoid_holes=false` differs from the original default boundary policy. The table records the actual setting for each backend.


Final PSNR uses foreground-sample-weighted MSE across heldout_left, heldout_right. Per-view scores remain in result.json; initial gates and forward latency use the saved first view.

| Metric | Original HKTex | Kernel-centric HKS camera pixels |
|---|---:|---:|
| Completed updates | 40 | 40 |
| Final kernel count | 1000 | 1000 |
| Original optimise call seconds (includes setup/verification/plots) | 10.993938786999934 | 9.513972769000247 |
| Training interval seconds (see scope) | 0.6919347280017973 | 0.5408038360001228 |
| Forward-only median seconds (fixed input visibility) | 0.00698746700072661 | 0.0047714739994262345 |
| Complete process wall seconds | 33.74611908899897 | 27.432498828999087 |
| Worker body seconds (excludes interpreter entry/initial source scan) | 27.53294980699866 | 24.81556504100081 |
| Last sampled-batch loss | 0.016200032085180283 | 0.01620214618742466 |
| Held-out deployed camera PSNR dB | 24.22794250047032 | 24.227220320409785 |
| Held-out common native-field PSNR dB | 24.22794250047032 | 24.227215533714865 |
| Peak allocated PyTorch bytes | 2079046656 | 114370048 |
| Peak reserved PyTorch bytes | 3680501760 | 1069547520 |
| Geodesic warning calls | 0 | 0 |
| Geodesic failed-sample events | 0 | 0 |
| Tracer avoid_holes (false = boundary stop) | False | False |

Matched controls and initial model/RNG/pool/held-out receipts: True.
Identical camera metadata trajectory (not pixel content): True.

## native

Held-out camera quality: `{"native_field": {"mse": 0.003777511106876413, "psnr_db": 24.22794250047032, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.0017040320672094822, "psnr_db": 27.68522236751778, "pixels": 2189, "values": 6567}, "heldout_right": {"mse": 0.006823716219514608, "psnr_db": 21.659790426350156, "pixels": 1490, "values": 4470}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh; linear radiance; PSNR reference peak=1", "reference_peak": 1.0}, "trained_backend": {"mse": 0.003777511106876413, "psnr_db": 24.22794250047032, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.0017040320672094822, "psnr_db": 27.68522236751778, "pixels": 2189, "values": 6567}, "heldout_right": {"mse": 0.006823716219514608, "psnr_db": 21.659790426350156, "pixels": 1490, "values": 4470}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh; linear radiance; PSNR reference peak=1", "reference_peak": 1.0}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 2079046656, "reserved_bytes": 3680501760, "scope": "Training after initial gates, before held-out evaluation/forward latency; PyTorch allocator only"}`.
Density count-change steps (zero-based): `[]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 1024, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `50364032`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 40, "raster_seconds": 0.03372042800037889, "target_seconds": 1.2033641210182395, "raster_calls": 40, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `null` / `null`.
Kernel-count trajectory: `[{"step": 0, "before": 1000, "after": 1000}, {"step": 1, "before": 1000, "after": 1000}, {"step": 2, "before": 1000, "after": 1000}, {"step": 3, "before": 1000, "after": 1000}, {"step": 4, "before": 1000, "after": 1000}, {"step": 5, "before": 1000, "after": 1000}, {"step": 6, "before": 1000, "after": 1000}, {"step": 7, "before": 1000, "after": 1000}, {"step": 8, "before": 1000, "after": 1000}, {"step": 9, "before": 1000, "after": 1000}, {"step": 10, "before": 1000, "after": 1000}, {"step": 11, "before": 1000, "after": 1000}, {"step": 12, "before": 1000, "after": 1000}, {"step": 13, "before": 1000, "after": 1000}, {"step": 14, "before": 1000, "after": 1000}, {"step": 15, "before": 1000, "after": 1000}, {"step": 16, "before": 1000, "after": 1000}, {"step": 17, "before": 1000, "after": 1000}, {"step": 18, "before": 1000, "after": 1000}, {"step": 19, "before": 1000, "after": 1000}, {"step": 20, "before": 1000, "after": 1000}, {"step": 21, "before": 1000, "after": 1000}, {"step": 22, "before": 1000, "after": 1000}, {"step": 23, "before": 1000, "after": 1000}, {"step": 24, "before": 1000, "after": 1000}, {"step": 25, "before": 1000, "after": 1000}, {"step": 26, "before": 1000, "after": 1000}, {"step": 27, "before": 1000, "after": 1000}, {"step": 28, "before": 1000, "after": 1000}, {"step": 29, "before": 1000, "after": 1000}, {"step": 30, "before": 1000, "after": 1000}, {"step": 31, "before": 1000, "after": 1000}, {"step": 32, "before": 1000, "after": 1000}, {"step": 33, "before": 1000, "after": 1000}, {"step": 34, "before": 1000, "after": 1000}, {"step": 35, "before": 1000, "after": 1000}, {"step": 36, "before": 1000, "after": 1000}, {"step": 37, "before": 1000, "after": 1000}, {"step": 38, "before": 1000, "after": 1000}, {"step": 39, "before": 1000, "after": 1000}]`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 11.189141424998525 |
| seed_and_mesh_data_setup | 0.9674456569991889 |
| sampler_cache_setup | 1.003680734000227 |
| trainer_model_and_spectral_setup | 1.7680439180003305 |
| controls_provenance_and_final_gpu_wait | 0.15273366299879854 |
| Original-loop setup before initial receipt | 1.268122878002032 |
| Initial receipt and RGB/VJP gates | 9.033804003000114 |

## hybrid

Held-out camera quality: `{"native_field": {"mse": 0.003778143478448615, "psnr_db": 24.227215533714865, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.0017043021507561207, "psnr_db": 27.684534079417485, "pixels": 2189, "values": 6567}, "heldout_right": {"mse": 0.006824880838394165, "psnr_db": 21.659049269508913, "pixels": 1490, "values": 4470}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh; linear radiance; PSNR reference peak=1", "reference_peak": 1.0}, "trained_backend": {"mse": 0.0037781393142671737, "psnr_db": 24.227220320409785, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.0017042995896190405, "psnr_db": 27.68454060577513, "pixels": 2189, "values": 6567}, "heldout_right": {"mse": 0.006824874319136143, "psnr_db": 21.659053417975684, "pixels": 1490, "values": 4470}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh; linear radiance; PSNR reference peak=1", "reference_peak": 1.0}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 114370048, "reserved_bytes": 1069547520, "scope": "Training after initial gates, before held-out evaluation/forward latency; PyTorch allocator only"}`.
Density count-change steps (zero-based): `[]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 1024, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `50364032`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 40, "raster_seconds": 0.03339536600833526, "target_seconds": 1.1463182310362754, "raster_calls": 40, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `{"visible_pixels": 2747, "visible_triangles": 179, "pixels_per_triangle": 15.346368715083798, "screen_tiles": 64, "scope": "Most recent HKS camera frame; not a whole-run average"}` / `{"backend": "kernel_centric", "approximate": true, "support_hops": 16, "dynamic_topology_policy": "fresh_kernel_graph_each_forward", "source_count": 1000, "fixed_hop_lookup": true, "fixed_hop_bytes": 967680, "discovered_pairs": 352267, "retained_pairs": 113335, "maximum_face_support": 716, "support_engine": "fused_graph_visibility", "influence_bound": "Fixed edge-hop truncation; no spectral conservativeness claim"}`.
Kernel-count trajectory: `[{"step": 0, "before": 1000, "after": 1000}, {"step": 1, "before": 1000, "after": 1000}, {"step": 2, "before": 1000, "after": 1000}, {"step": 3, "before": 1000, "after": 1000}, {"step": 4, "before": 1000, "after": 1000}, {"step": 5, "before": 1000, "after": 1000}, {"step": 6, "before": 1000, "after": 1000}, {"step": 7, "before": 1000, "after": 1000}, {"step": 8, "before": 1000, "after": 1000}, {"step": 9, "before": 1000, "after": 1000}, {"step": 10, "before": 1000, "after": 1000}, {"step": 11, "before": 1000, "after": 1000}, {"step": 12, "before": 1000, "after": 1000}, {"step": 13, "before": 1000, "after": 1000}, {"step": 14, "before": 1000, "after": 1000}, {"step": 15, "before": 1000, "after": 1000}, {"step": 16, "before": 1000, "after": 1000}, {"step": 17, "before": 1000, "after": 1000}, {"step": 18, "before": 1000, "after": 1000}, {"step": 19, "before": 1000, "after": 1000}, {"step": 20, "before": 1000, "after": 1000}, {"step": 21, "before": 1000, "after": 1000}, {"step": 22, "before": 1000, "after": 1000}, {"step": 23, "before": 1000, "after": 1000}, {"step": 24, "before": 1000, "after": 1000}, {"step": 25, "before": 1000, "after": 1000}, {"step": 26, "before": 1000, "after": 1000}, {"step": 27, "before": 1000, "after": 1000}, {"step": 28, "before": 1000, "after": 1000}, {"step": 29, "before": 1000, "after": 1000}, {"step": 30, "before": 1000, "after": 1000}, {"step": 31, "before": 1000, "after": 1000}, {"step": 32, "before": 1000, "after": 1000}, {"step": 33, "before": 1000, "after": 1000}, {"step": 34, "before": 1000, "after": 1000}, {"step": 35, "before": 1000, "after": 1000}, {"step": 36, "before": 1000, "after": 1000}, {"step": 37, "before": 1000, "after": 1000}, {"step": 38, "before": 1000, "after": 1000}, {"step": 39, "before": 1000, "after": 1000}]`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 10.914142911999079 |
| seed_and_mesh_data_setup | 0.9822126639992348 |
| sampler_cache_setup | 0.9072121190001781 |
| trainer_model_and_spectral_setup | 1.1110501469993324 |
| controls_provenance_and_final_gpu_wait | 0.1492071290012973 |
| Original-loop setup before initial receipt | 1.1900118449993897 |
| Initial receipt and RGB/VJP gates | 7.783124522000435 |

The original loop is inherited. Original optimization policies are the default; custom HKS policies are explicitly labeled when selected. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and original plots when enabled. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
