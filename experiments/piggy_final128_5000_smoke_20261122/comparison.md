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
GPU/eager implementation checks: `True`; native-field equivalence: `False`.
Approximation accepted: `True`; initial PSNR drop dB: `-0.0018622896600169938`.
Graph support missing native selected weight fraction: `0.12062981724739075`.
Native-candidate replay: {"samples": 943, "candidate_ids_equal": true, "native_response_max_abs": 9.5367431640625e-06, "native_rgb_max_abs": 3.814697265625e-06, "native_top_ids_equal": true, "operator_rgb_max_abs": 3.2782554626464844e-07, "operator_contributions": {"ordered_ids_equal": true, "membership_equal": true, "weights_by_source_close": true, "padding_valid": true, "rows_with_different_membership": 0, "max_weight_error_same_membership": 4.112720489501953e-06, "passed": true}, "operator_passed": true}.
Replay/native parameter VJPs all close: `True`.

**Boundary-stop experiment:** `avoid_holes=false` differs from the original default boundary policy. The table records the actual setting for each backend.


Final PSNR uses foreground-sample-weighted MSE across heldout_left, heldout_right. Per-view scores remain in result.json; initial gates and forward latency use the saved first view.

| Metric | Original HKTex | Kernel-centric HKS camera pixels |
|---|---:|---:|
| Completed updates | 40 | 40 |
| Final kernel count | 5000 | 5000 |
| Original optimise call seconds (includes setup/verification/plots) | 6.040630955249071 | 11.885515009984374 |
| Training interval seconds (see scope) | 0.9574528019875288 | 0.6170896254479885 |
| Forward-only median seconds (fixed input visibility) | 0.01425706036388874 | 0.005446333438158035 |
| Complete process wall seconds | 25.28099094517529 | 30.69186190329492 |
| Worker body seconds (excludes interpreter entry/initial source scan) | 23.22038684040308 | 28.611731285229325 |
| Last sampled-batch loss | 0.19227823615074158 | 0.19391721487045288 |
| Held-out deployed camera PSNR dB | 13.483764485900032 | 13.451617357237316 |
| Held-out common native-field PSNR dB | 13.483764485900032 | 13.429414618696185 |
| Peak allocated PyTorch bytes | 6044395008 | 1423056384 |
| Peak reserved PyTorch bytes | 7960788992 | 2434793472 |
| Geodesic warning calls | 0 | 0 |
| Geodesic failed-sample events | 0 | 0 |
| Tracer avoid_holes (false = boundary stop) | False | False |

Matched controls and initial model/RNG/pool/held-out receipts: True.
Identical camera metadata trajectory (not pixel content): True.

## native

Held-out camera quality: `{"native_field": {"mse": 0.04483565837589663, "psnr_db": 13.483764485900032, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.020343394950032234, "psnr_db": 16.915765693566232, "pixels": 4580, "values": 13740}, "heldout_right": {"mse": 0.07439417392015457, "psnr_db": 11.284610743116666, "pixels": 3795, "values": 11385}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh; linear radiance; PSNR reference peak=1", "reference_peak": 1.0}, "trained_backend": {"mse": 0.04483565837589663, "psnr_db": 13.483764485900032, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.020343394950032234, "psnr_db": 16.915765693566232, "pixels": 4580, "values": 13740}, "heldout_right": {"mse": 0.07439417392015457, "psnr_db": 11.284610743116666, "pixels": 3795, "values": 11385}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh; linear radiance; PSNR reference peak=1", "reference_peak": 1.0}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 6044395008, "reserved_bytes": 7960788992, "scope": "Training after initial gates, before held-out evaluation/forward latency; PyTorch allocator only"}`.
Density count-change steps (zero-based): `[]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 1024, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `2534736`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 40, "raster_seconds": 0.04042447730898857, "target_seconds": 1.0687266923487186, "raster_calls": 40, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `null` / `null`.
Kernel-count trajectory: `[{"step": 0, "before": 5000, "after": 5000}, {"step": 1, "before": 5000, "after": 5000}, {"step": 2, "before": 5000, "after": 5000}, {"step": 3, "before": 5000, "after": 5000}, {"step": 4, "before": 5000, "after": 5000}, {"step": 5, "before": 5000, "after": 5000}, {"step": 6, "before": 5000, "after": 5000}, {"step": 7, "before": 5000, "after": 5000}, {"step": 8, "before": 5000, "after": 5000}, {"step": 9, "before": 5000, "after": 5000}, {"step": 10, "before": 5000, "after": 5000}, {"step": 11, "before": 5000, "after": 5000}, {"step": 12, "before": 5000, "after": 5000}, {"step": 13, "before": 5000, "after": 5000}, {"step": 14, "before": 5000, "after": 5000}, {"step": 15, "before": 5000, "after": 5000}, {"step": 16, "before": 5000, "after": 5000}, {"step": 17, "before": 5000, "after": 5000}, {"step": 18, "before": 5000, "after": 5000}, {"step": 19, "before": 5000, "after": 5000}, {"step": 20, "before": 5000, "after": 5000}, {"step": 21, "before": 5000, "after": 5000}, {"step": 22, "before": 5000, "after": 5000}, {"step": 23, "before": 5000, "after": 5000}, {"step": 24, "before": 5000, "after": 5000}, {"step": 25, "before": 5000, "after": 5000}, {"step": 26, "before": 5000, "after": 5000}, {"step": 27, "before": 5000, "after": 5000}, {"step": 28, "before": 5000, "after": 5000}, {"step": 29, "before": 5000, "after": 5000}, {"step": 30, "before": 5000, "after": 5000}, {"step": 31, "before": 5000, "after": 5000}, {"step": 32, "before": 5000, "after": 5000}, {"step": 33, "before": 5000, "after": 5000}, {"step": 34, "before": 5000, "after": 5000}, {"step": 35, "before": 5000, "after": 5000}, {"step": 36, "before": 5000, "after": 5000}, {"step": 37, "before": 5000, "after": 5000}, {"step": 38, "before": 5000, "after": 5000}, {"step": 39, "before": 5000, "after": 5000}]`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 6.314826421439648 |
| seed_and_mesh_data_setup | 0.05742431618273258 |
| sampler_cache_setup | 0.3595220297574997 |
| trainer_model_and_spectral_setup | 2.672955894842744 |
| controls_provenance_and_final_gpu_wait | 2.516730112954974 |
| Original-loop setup before initial receipt | 1.0524760708212852 |
| Initial receipt and RGB/VJP gates | 4.030669132247567 |

## hybrid

Held-out camera quality: `{"native_field": {"mse": 0.04540028071225579, "psnr_db": 13.429414618696185, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.02077123150229454, "psnr_db": 16.825377538839767, "pixels": 4580, "values": 13740}, "heldout_right": {"mse": 0.0751238763332367, "psnr_db": 11.242220109083314, "pixels": 3795, "values": 11385}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh; linear radiance; PSNR reference peak=1", "reference_peak": 1.0}, "trained_backend": {"mse": 0.04516876999121993, "psnr_db": 13.451617357237316, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.020491376519203186, "psnr_db": 16.88428866654224, "pixels": 4580, "values": 13740}, "heldout_right": {"mse": 0.07495070993900299, "psnr_db": 11.252242491248243, "pixels": 3795, "values": 11385}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh; linear radiance; PSNR reference peak=1", "reference_peak": 1.0}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 1423056384, "reserved_bytes": 2434793472, "scope": "Training after initial gates, before held-out evaluation/forward latency; PyTorch allocator only"}`.
Density count-change steps (zero-based): `[]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 1024, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `2534736`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 40, "raster_seconds": 0.038789378479123116, "target_seconds": 1.0607614647597075, "raster_calls": 40, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `{"visible_pixels": 6568, "visible_triangles": 5059, "pixels_per_triangle": 1.2982802925479344, "screen_tiles": 256, "scope": "Most recent HKS camera frame; not a whole-run average"}` / `{"backend": "kernel_centric", "approximate": true, "support_hops": 16, "dynamic_topology_policy": "fresh_kernel_graph_each_forward", "source_count": 5000, "fixed_hop_lookup": true, "fixed_hop_bytes": 109295008, "discovered_pairs": 2110286, "retained_pairs": 386899, "maximum_face_support": 189, "support_engine": "fused_graph_visibility", "influence_bound": "Fixed edge-hop truncation; no spectral conservativeness claim"}`.
Kernel-count trajectory: `[{"step": 0, "before": 5000, "after": 5000}, {"step": 1, "before": 5000, "after": 5000}, {"step": 2, "before": 5000, "after": 5000}, {"step": 3, "before": 5000, "after": 5000}, {"step": 4, "before": 5000, "after": 5000}, {"step": 5, "before": 5000, "after": 5000}, {"step": 6, "before": 5000, "after": 5000}, {"step": 7, "before": 5000, "after": 5000}, {"step": 8, "before": 5000, "after": 5000}, {"step": 9, "before": 5000, "after": 5000}, {"step": 10, "before": 5000, "after": 5000}, {"step": 11, "before": 5000, "after": 5000}, {"step": 12, "before": 5000, "after": 5000}, {"step": 13, "before": 5000, "after": 5000}, {"step": 14, "before": 5000, "after": 5000}, {"step": 15, "before": 5000, "after": 5000}, {"step": 16, "before": 5000, "after": 5000}, {"step": 17, "before": 5000, "after": 5000}, {"step": 18, "before": 5000, "after": 5000}, {"step": 19, "before": 5000, "after": 5000}, {"step": 20, "before": 5000, "after": 5000}, {"step": 21, "before": 5000, "after": 5000}, {"step": 22, "before": 5000, "after": 5000}, {"step": 23, "before": 5000, "after": 5000}, {"step": 24, "before": 5000, "after": 5000}, {"step": 25, "before": 5000, "after": 5000}, {"step": 26, "before": 5000, "after": 5000}, {"step": 27, "before": 5000, "after": 5000}, {"step": 28, "before": 5000, "after": 5000}, {"step": 29, "before": 5000, "after": 5000}, {"step": 30, "before": 5000, "after": 5000}, {"step": 31, "before": 5000, "after": 5000}, {"step": 32, "before": 5000, "after": 5000}, {"step": 33, "before": 5000, "after": 5000}, {"step": 34, "before": 5000, "after": 5000}, {"step": 35, "before": 5000, "after": 5000}, {"step": 36, "before": 5000, "after": 5000}, {"step": 37, "before": 5000, "after": 5000}, {"step": 38, "before": 5000, "after": 5000}, {"step": 39, "before": 5000, "after": 5000}]`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 6.145636692643166 |
| seed_and_mesh_data_setup | 0.058231936767697334 |
| sampler_cache_setup | 0.5404789876192808 |
| trainer_model_and_spectral_setup | 2.5994343757629395 |
| controls_provenance_and_final_gpu_wait | 2.555641023442149 |
| Original-loop setup before initial receipt | 1.0480945687741041 |
| Initial receipt and RGB/VJP gates | 10.2202980350703 |

The original loop is inherited. Original optimization policies are the default; custom HKS policies are explicitly labeled when selected. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and original plots when enabled. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
