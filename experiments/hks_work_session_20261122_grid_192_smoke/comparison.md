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

Triangle rasterization backend: `nvdiffrast`; fresh GPU mode retains visibility on device for HKS. Actual camera tiles, image-space texture loss, adaptive density and original-loop optimization. Unlit RGB; final quality aggregates recorded held-out views, while initial checks and forward latency use the saved first view.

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
Approximation accepted: `True`; initial PSNR drop dB: `-0.6121252232896095`.
Graph support missing native selected weight fraction: `0.15075206756591797`.
Native-candidate replay: {"samples": 887, "candidate_ids_equal": true, "native_response_max_abs": 1.5735626220703125e-05, "native_rgb_max_abs": 0.01202613115310669, "native_top_ids_equal": false, "operator_rgb_max_abs": 2.086162567138672e-07, "operator_contributions": {"ordered_ids_equal": true, "membership_equal": true, "weights_by_source_close": true, "padding_valid": true, "rows_with_different_membership": 0, "max_weight_error_same_membership": 4.082918167114258e-06, "passed": true}, "operator_passed": true}.
Replay/native parameter VJPs all close: `False`.

**Boundary-stop experiment:** `avoid_holes=false` differs from the original default boundary policy. The table records the actual setting for each backend.


Final PSNR uses foreground-sample-weighted MSE across heldout_left, heldout_right. Per-view scores remain in result.json; initial gates and forward latency use the saved first view.

| Metric | Original HKTex | Kernel-centric HKS camera pixels |
|---|---:|---:|
| Completed updates | 40 | 40 |
| Final kernel count | 5000 | 5000 |
| Original optimise call seconds (includes setup/verification/plots) | 26.63181901200005 | 42.003045976001886 |
| Training interval seconds (see scope) | 2.221215725003276 | 0.6113693040024373 |
| Forward-only median seconds (fixed input visibility) | 0.020230658003129065 | 0.007374786997388583 |
| Complete process wall seconds | 63.70678716999828 | 78.26550367200252 |
| Worker body seconds (excludes interpreter entry/initial source scan) | 61.137382193999656 | 75.16495008600032 |
| Last sampled-batch loss | 0.023703107610344887 | 0.02455711178481579 |
| Held-out deployed camera PSNR dB | 18.583270989361115 | 18.873969410844744 |
| Held-out common native-field PSNR dB | 18.583270989361115 | 17.562751536520736 |
| Peak allocated PyTorch bytes | 26975950848 | 2716879360 |
| Peak reserved PyTorch bytes | 31474057216 | 12190744576 |
| Geodesic warning calls | 0 | 0 |
| Geodesic failed-sample events | 0 | 0 |
| Tracer avoid_holes (false = boundary stop) | False | False |

Matched controls and initial model/RNG/pool/held-out receipts: True.
Identical camera metadata trajectory (not pixel content): True.

## native

Held-out camera quality: `{"native_field": {"mse": 0.013857117548714524, "psnr_db": 18.583270989361115, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.011216137558221817, "psnr_db": 19.501566730212883, "pixels": 8109, "values": 24327}, "heldout_right": {"mse": 0.01896217279136181, "psnr_db": 17.221119002662316, "pixels": 4195, "values": 12585}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh"}, "trained_backend": {"mse": 0.013857117548714524, "psnr_db": 18.583270989361115, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.011216137558221817, "psnr_db": 19.501566730212883, "pixels": 8109, "values": 24327}, "heldout_right": {"mse": 0.01896217279136181, "psnr_db": 17.221119002662316, "pixels": 4195, "values": 12585}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh"}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 26975950848, "reserved_bytes": 31474057216, "scope": "Training after initial gates, before held-out evaluation/forward latency; PyTorch allocator only"}`.
Density count-change steps (zero-based): `[]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 1024, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `205527616`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 40, "raster_seconds": 0.041207523019693326, "target_seconds": 0.03199497595051071, "raster_calls": 40, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `null` / `null`.
Kernel-count trajectory: `[{"step": 0, "before": 5000, "after": 5000}, {"step": 1, "before": 5000, "after": 5000}, {"step": 2, "before": 5000, "after": 5000}, {"step": 3, "before": 5000, "after": 5000}, {"step": 4, "before": 5000, "after": 5000}, {"step": 5, "before": 5000, "after": 5000}, {"step": 6, "before": 5000, "after": 5000}, {"step": 7, "before": 5000, "after": 5000}, {"step": 8, "before": 5000, "after": 5000}, {"step": 9, "before": 5000, "after": 5000}, {"step": 10, "before": 5000, "after": 5000}, {"step": 11, "before": 5000, "after": 5000}, {"step": 12, "before": 5000, "after": 5000}, {"step": 13, "before": 5000, "after": 5000}, {"step": 14, "before": 5000, "after": 5000}, {"step": 15, "before": 5000, "after": 5000}, {"step": 16, "before": 5000, "after": 5000}, {"step": 17, "before": 5000, "after": 5000}, {"step": 18, "before": 5000, "after": 5000}, {"step": 19, "before": 5000, "after": 5000}, {"step": 20, "before": 5000, "after": 5000}, {"step": 21, "before": 5000, "after": 5000}, {"step": 22, "before": 5000, "after": 5000}, {"step": 23, "before": 5000, "after": 5000}, {"step": 24, "before": 5000, "after": 5000}, {"step": 25, "before": 5000, "after": 5000}, {"step": 26, "before": 5000, "after": 5000}, {"step": 27, "before": 5000, "after": 5000}, {"step": 28, "before": 5000, "after": 5000}, {"step": 29, "before": 5000, "after": 5000}, {"step": 30, "before": 5000, "after": 5000}, {"step": 31, "before": 5000, "after": 5000}, {"step": 32, "before": 5000, "after": 5000}, {"step": 33, "before": 5000, "after": 5000}, {"step": 34, "before": 5000, "after": 5000}, {"step": 35, "before": 5000, "after": 5000}, {"step": 36, "before": 5000, "after": 5000}, {"step": 37, "before": 5000, "after": 5000}, {"step": 38, "before": 5000, "after": 5000}, {"step": 39, "before": 5000, "after": 5000}]`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 16.29914687100245 |
| seed_and_mesh_data_setup | 0.5927711369949975 |
| sampler_cache_setup | 2.5495388750059647 |
| trainer_model_and_spectral_setup | 4.351819732997683 |
| controls_provenance_and_final_gpu_wait | 4.204192548997526 |
| Original-loop setup before initial receipt | 13.212328977002471 |
| Initial receipt and RGB/VJP gates | 11.198198917998525 |

## hybrid

Held-out camera quality: `{"native_field": {"mse": 0.017527696570052712, "psnr_db": 17.562751536520736, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.013952500186860561, "psnr_db": 18.5534796299496, "pixels": 8109, "values": 24327}, "heldout_right": {"mse": 0.024438606575131416, "psnr_db": 16.11923560049093, "pixels": 4195, "values": 12585}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh"}, "trained_backend": {"mse": 0.012959942029457858, "psnr_db": 18.873969410844744, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.010910789482295513, "psnr_db": 19.621438236188446, "pixels": 8109, "values": 24327}, "heldout_right": {"mse": 0.016920985653996468, "psnr_db": 17.715743427376548, "pixels": 4195, "values": 12585}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh"}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 2716879360, "reserved_bytes": 12190744576, "scope": "Training after initial gates, before held-out evaluation/forward latency; PyTorch allocator only"}`.
Density count-change steps (zero-based): `[]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 1024, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `205527616`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 40, "raster_seconds": 0.04077480702108005, "target_seconds": 0.03186793495842721, "raster_calls": 40, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `{"visible_pixels": 34294, "visible_triangles": 4618, "pixels_per_triangle": 7.426158510177566, "screen_tiles": 576, "scope": "Most recent HKS camera frame; not a whole-run average"}` / `{"backend": "kernel_centric", "approximate": true, "support_hops": 16, "dynamic_topology_policy": "fresh_kernel_graph_each_forward", "source_count": 5000, "fixed_hop_lookup": true, "fixed_hop_bytes": 362700000, "discovered_pairs": 2640258, "retained_pairs": 343510, "maximum_face_support": 1258, "support_engine": "fused_graph_visibility", "influence_bound": "Fixed edge-hop truncation; no spectral conservativeness claim"}`.
Kernel-count trajectory: `[{"step": 0, "before": 5000, "after": 5000}, {"step": 1, "before": 5000, "after": 5000}, {"step": 2, "before": 5000, "after": 5000}, {"step": 3, "before": 5000, "after": 5000}, {"step": 4, "before": 5000, "after": 5000}, {"step": 5, "before": 5000, "after": 5000}, {"step": 6, "before": 5000, "after": 5000}, {"step": 7, "before": 5000, "after": 5000}, {"step": 8, "before": 5000, "after": 5000}, {"step": 9, "before": 5000, "after": 5000}, {"step": 10, "before": 5000, "after": 5000}, {"step": 11, "before": 5000, "after": 5000}, {"step": 12, "before": 5000, "after": 5000}, {"step": 13, "before": 5000, "after": 5000}, {"step": 14, "before": 5000, "after": 5000}, {"step": 15, "before": 5000, "after": 5000}, {"step": 16, "before": 5000, "after": 5000}, {"step": 17, "before": 5000, "after": 5000}, {"step": 18, "before": 5000, "after": 5000}, {"step": 19, "before": 5000, "after": 5000}, {"step": 20, "before": 5000, "after": 5000}, {"step": 21, "before": 5000, "after": 5000}, {"step": 22, "before": 5000, "after": 5000}, {"step": 23, "before": 5000, "after": 5000}, {"step": 24, "before": 5000, "after": 5000}, {"step": 25, "before": 5000, "after": 5000}, {"step": 26, "before": 5000, "after": 5000}, {"step": 27, "before": 5000, "after": 5000}, {"step": 28, "before": 5000, "after": 5000}, {"step": 29, "before": 5000, "after": 5000}, {"step": 30, "before": 5000, "after": 5000}, {"step": 31, "before": 5000, "after": 5000}, {"step": 32, "before": 5000, "after": 5000}, {"step": 33, "before": 5000, "after": 5000}, {"step": 34, "before": 5000, "after": 5000}, {"step": 35, "before": 5000, "after": 5000}, {"step": 36, "before": 5000, "after": 5000}, {"step": 37, "before": 5000, "after": 5000}, {"step": 38, "before": 5000, "after": 5000}, {"step": 39, "before": 5000, "after": 5000}]`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 15.693015295997611 |
| seed_and_mesh_data_setup | 0.6059476919981535 |
| sampler_cache_setup | 2.996477592001611 |
| trainer_model_and_spectral_setup | 3.657493507002073 |
| controls_provenance_and_final_gpu_wait | 4.2205097539990675 |
| Original-loop setup before initial receipt | 13.164673211998888 |
| Initial receipt and RGB/VJP gates | 28.22697007899842 |

The original loop is inherited. Original optimization policies are the default; custom HKS policies are explicitly labeled when selected. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and original plots when enabled. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
