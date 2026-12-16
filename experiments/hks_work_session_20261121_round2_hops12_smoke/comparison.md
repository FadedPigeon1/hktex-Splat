# Original HKTex versus HKS: rasterized camera training

Rasterized camera pixels for both; visibility policy fresh; real screen tiles; no importance pool. Inherited original optimisation loop; native density/optimizers stay original. Requested HKS policies are recorded explicitly. Adaptive sampling and density decisions may diverge after learning diverges. No speedup claim is inferred from these experimental full-training records.

HKS fixed sampling-probability cache: `False`; training plots: `False`.

Conservative support pruning requested: `none` (eligible shapes only).

Corner coefficient execution: `serial`.

Persistent candidate index: `none`; live coefficients are recomputed.

**Approximation experiment:** strict GPU/eager operator checks remain required. Initial target PSNR may be up to 0.5 dB below native. Final quality and speed are unvalidated until measured.

**Approximate kernel-centric HKS:** source-seeded edge-hop support, 12 hops; strict native-field validation required.

Association: kernel-seeded mesh-edge graph; legacy selector-merge setting is inactive.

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

Validation diagnostics for hybrid_verify (not performance measurements):
GPU/eager implementation checks: `True`; native-field equivalence: `False`.
Approximation accepted: `True`; initial PSNR drop dB: `-1.03190225267612`.
Graph support missing native selected weight fraction: `0.29264765977859497`.
Native-candidate replay: {"samples": 1003, "candidate_ids_equal": true, "native_response_max_abs": 1.3589859008789062e-05, "native_rgb_max_abs": 0.030718982219696045, "native_top_ids_equal": false, "operator_rgb_max_abs": 1.1920928955078125e-07, "operator_contributions": {"ordered_ids_equal": true, "membership_equal": true, "weights_by_source_close": true, "padding_valid": true, "rows_with_different_membership": 0, "max_weight_error_same_membership": 3.039836883544922e-06, "passed": true}, "operator_passed": true}.
Replay/native parameter VJPs all close: `False`.

**Boundary-stop experiment:** `avoid_holes=false` differs from the original default boundary policy. The table records the actual setting for each backend.


Final PSNR uses foreground-sample-weighted MSE across heldout_left, heldout_right. Per-view scores remain in result.json; initial gates and forward latency use the saved first view.

| Metric | Original HKTex | Kernel-centric HKS camera pixels |
|---|---:|---:|
| Completed updates | 40 | 40 |
| Final kernel count | 5000 | 5000 |
| Original optimise call seconds (includes setup/verification/plots) | 34.333000369369984 | 50.714719500392675 |
| Training interval seconds (see scope) | 1.7995873913168907 | 0.5672325398772955 |
| Forward-only median seconds (fixed input visibility) | 0.01605972833931446 | 0.007701868191361427 |
| Complete process wall seconds | 69.5989290419966 | 83.84973642416298 |
| Worker body seconds (excludes interpreter entry/initial source scan) | 66.82585380226374 | 81.09093057364225 |
| Last sampled-batch loss | 0.02378438040614128 | 0.024377699941396713 |
| Held-out deployed camera PSNR dB | 18.559726052296217 | 19.053102699282608 |
| Held-out common native-field PSNR dB | 18.559726052296217 | 17.07134807325735 |
| Peak allocated PyTorch bytes | 13286290432 | 2575685632 |
| Peak reserved PyTorch bytes | 18400411648 | 12186550272 |
| Geodesic warning calls | 0 | 0 |
| Geodesic failed-sample events | 0 | 0 |
| Tracer avoid_holes (false = boundary stop) | False | False |

Matched controls and initial model/RNG/pool/held-out receipts: True.
Identical camera metadata trajectory (not pixel content): True.

## native

Held-out camera quality: `{"native_field": {"mse": 0.013932446843622699, "psnr_db": 18.559726052296217, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.011035094037652016, "psnr_db": 19.572239615635542, "pixels": 3605, "values": 10815}, "heldout_right": {"mse": 0.019532959908246994, "psnr_db": 17.092319413297943, "pixels": 1865, "values": 5595}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh"}, "trained_backend": {"mse": 0.013932446843622699, "psnr_db": 18.559726052296217, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.011035094037652016, "psnr_db": 19.572239615635542, "pixels": 3605, "values": 10815}, "heldout_right": {"mse": 0.019532959908246994, "psnr_db": 17.092319413297943, "pixels": 1865, "values": 5595}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh"}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 13286290432, "reserved_bytes": 18400411648, "scope": "Training after initial gates, before held-out evaluation/forward latency; PyTorch allocator only"}`.
Density count-change steps (zero-based): `[]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 1024, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `205527616`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 40, "raster_seconds": 0.03905046544969082, "target_seconds": 0.029607420787215233, "raster_calls": 40, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `null` / `null`.
Kernel-count trajectory: `[{"step": 0, "before": 5000, "after": 5000}, {"step": 1, "before": 5000, "after": 5000}, {"step": 2, "before": 5000, "after": 5000}, {"step": 3, "before": 5000, "after": 5000}, {"step": 4, "before": 5000, "after": 5000}, {"step": 5, "before": 5000, "after": 5000}, {"step": 6, "before": 5000, "after": 5000}, {"step": 7, "before": 5000, "after": 5000}, {"step": 8, "before": 5000, "after": 5000}, {"step": 9, "before": 5000, "after": 5000}, {"step": 10, "before": 5000, "after": 5000}, {"step": 11, "before": 5000, "after": 5000}, {"step": 12, "before": 5000, "after": 5000}, {"step": 13, "before": 5000, "after": 5000}, {"step": 14, "before": 5000, "after": 5000}, {"step": 15, "before": 5000, "after": 5000}, {"step": 16, "before": 5000, "after": 5000}, {"step": 17, "before": 5000, "after": 5000}, {"step": 18, "before": 5000, "after": 5000}, {"step": 19, "before": 5000, "after": 5000}, {"step": 20, "before": 5000, "after": 5000}, {"step": 21, "before": 5000, "after": 5000}, {"step": 22, "before": 5000, "after": 5000}, {"step": 23, "before": 5000, "after": 5000}, {"step": 24, "before": 5000, "after": 5000}, {"step": 25, "before": 5000, "after": 5000}, {"step": 26, "before": 5000, "after": 5000}, {"step": 27, "before": 5000, "after": 5000}, {"step": 28, "before": 5000, "after": 5000}, {"step": 29, "before": 5000, "after": 5000}, {"step": 30, "before": 5000, "after": 5000}, {"step": 31, "before": 5000, "after": 5000}, {"step": 32, "before": 5000, "after": 5000}, {"step": 33, "before": 5000, "after": 5000}, {"step": 34, "before": 5000, "after": 5000}, {"step": 35, "before": 5000, "after": 5000}, {"step": 36, "before": 5000, "after": 5000}, {"step": 37, "before": 5000, "after": 5000}, {"step": 38, "before": 5000, "after": 5000}, {"step": 39, "before": 5000, "after": 5000}]`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 13.564663909375668 |
| seed_and_mesh_data_setup | 0.577272891998291 |
| sampler_cache_setup | 1.9950642324984074 |
| trainer_model_and_spectral_setup | 3.729298947378993 |
| controls_provenance_and_final_gpu_wait | 4.205960301682353 |
| Original-loop setup before initial receipt | 13.1615608651191 |
| Initial receipt and RGB/VJP gates | 19.37181776575744 |

## hybrid

Held-out camera quality: `{"native_field": {"mse": 0.019627509339009384, "psnr_db": 17.07134807325735, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.015234874561429024, "psnr_db": 18.171611172538093, "pixels": 3605, "values": 10815}, "heldout_right": {"mse": 0.02811836637556553, "psnr_db": 15.510099146154623, "pixels": 1865, "values": 5595}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh"}, "trained_backend": {"mse": 0.012436258195434617, "psnr_db": 19.053102699282608, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.010418382473289967, "psnr_db": 19.82199703057067, "pixels": 3605, "values": 10815}, "heldout_right": {"mse": 0.01633676327764988, "psnr_db": 17.86833983905084, "pixels": 1865, "values": 5595}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh"}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 2575685632, "reserved_bytes": 12186550272, "scope": "Training after initial gates, before held-out evaluation/forward latency; PyTorch allocator only"}`.
Density count-change steps (zero-based): `[]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 1024, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `205527616`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 40, "raster_seconds": 0.03984011337161064, "target_seconds": 0.029781313613057137, "raster_calls": 40, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `{"visible_pixels": 15256, "visible_triangles": 4288, "pixels_per_triangle": 3.5578358208955225, "screen_tiles": 256, "scope": "Most recent HKS camera frame; not a whole-run average"}` / `{"backend": "kernel_centric", "approximate": true, "support_hops": 12, "dynamic_topology_policy": "fresh_kernel_graph_each_forward", "source_count": 5000, "fixed_hop_lookup": true, "fixed_hop_bytes": 189000000, "discovered_pairs": 1441277, "retained_pairs": 135621, "maximum_face_support": 1000, "support_engine": "fused_graph_visibility", "influence_bound": "Fixed edge-hop truncation; no spectral conservativeness claim"}`.
Kernel-count trajectory: `[{"step": 0, "before": 5000, "after": 5000}, {"step": 1, "before": 5000, "after": 5000}, {"step": 2, "before": 5000, "after": 5000}, {"step": 3, "before": 5000, "after": 5000}, {"step": 4, "before": 5000, "after": 5000}, {"step": 5, "before": 5000, "after": 5000}, {"step": 6, "before": 5000, "after": 5000}, {"step": 7, "before": 5000, "after": 5000}, {"step": 8, "before": 5000, "after": 5000}, {"step": 9, "before": 5000, "after": 5000}, {"step": 10, "before": 5000, "after": 5000}, {"step": 11, "before": 5000, "after": 5000}, {"step": 12, "before": 5000, "after": 5000}, {"step": 13, "before": 5000, "after": 5000}, {"step": 14, "before": 5000, "after": 5000}, {"step": 15, "before": 5000, "after": 5000}, {"step": 16, "before": 5000, "after": 5000}, {"step": 17, "before": 5000, "after": 5000}, {"step": 18, "before": 5000, "after": 5000}, {"step": 19, "before": 5000, "after": 5000}, {"step": 20, "before": 5000, "after": 5000}, {"step": 21, "before": 5000, "after": 5000}, {"step": 22, "before": 5000, "after": 5000}, {"step": 23, "before": 5000, "after": 5000}, {"step": 24, "before": 5000, "after": 5000}, {"step": 25, "before": 5000, "after": 5000}, {"step": 26, "before": 5000, "after": 5000}, {"step": 27, "before": 5000, "after": 5000}, {"step": 28, "before": 5000, "after": 5000}, {"step": 29, "before": 5000, "after": 5000}, {"step": 30, "before": 5000, "after": 5000}, {"step": 31, "before": 5000, "after": 5000}, {"step": 32, "before": 5000, "after": 5000}, {"step": 33, "before": 5000, "after": 5000}, {"step": 34, "before": 5000, "after": 5000}, {"step": 35, "before": 5000, "after": 5000}, {"step": 36, "before": 5000, "after": 5000}, {"step": 37, "before": 5000, "after": 5000}, {"step": 38, "before": 5000, "after": 5000}, {"step": 39, "before": 5000, "after": 5000}]`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 12.792750850319862 |
| seed_and_mesh_data_setup | 0.557798346504569 |
| sampler_cache_setup | 1.9249589834362268 |
| trainer_model_and_spectral_setup | 3.9118425715714693 |
| controls_provenance_and_final_gpu_wait | 4.236696353182197 |
| Original-loop setup before initial receipt | 13.11100379191339 |
| Initial receipt and RGB/VJP gates | 37.036447912454605 |

The original loop is inherited. Original optimization policies are the default; custom HKS policies are explicitly labeled when selected. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and original plots when enabled. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
