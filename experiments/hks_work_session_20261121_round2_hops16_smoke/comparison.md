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
Approximation accepted: `True`; initial PSNR drop dB: `-0.35342056905617375`.
Graph support missing native selected weight fraction: `0.12926411628723145`.
Native-candidate replay: {"samples": 1003, "candidate_ids_equal": true, "native_response_max_abs": 1.3589859008789062e-05, "native_rgb_max_abs": 0.030718982219696045, "native_top_ids_equal": false, "operator_rgb_max_abs": 1.1920928955078125e-07, "operator_contributions": {"ordered_ids_equal": true, "membership_equal": true, "weights_by_source_close": true, "padding_valid": true, "rows_with_different_membership": 0, "max_weight_error_same_membership": 2.9802322387695312e-06, "passed": true}, "operator_passed": true}.
Replay/native parameter VJPs all close: `False`.

**Boundary-stop experiment:** `avoid_holes=false` differs from the original default boundary policy. The table records the actual setting for each backend.


Final PSNR uses foreground-sample-weighted MSE across heldout_left, heldout_right. Per-view scores remain in result.json; initial gates and forward latency use the saved first view.

| Metric | Original HKTex | Kernel-centric HKS camera pixels |
|---|---:|---:|
| Completed updates | 40 | 40 |
| Final kernel count | 5000 | 5000 |
| Original optimise call seconds (includes setup/verification/plots) | 25.86538117006421 | 30.36299736611545 |
| Training interval seconds (see scope) | 2.5952636804431677 | 0.5614280086010695 |
| Forward-only median seconds (fixed input visibility) | 0.016059350222349167 | 0.0073775798082351685 |
| Complete process wall seconds | 55.38092520646751 | 62.591797295957804 |
| Worker body seconds (excludes interpreter entry/initial source scan) | 52.88170258514583 | 60.019038427621126 |
| Last sampled-batch loss | 0.02377302758395672 | 0.024947531521320343 |
| Held-out deployed camera PSNR dB | 18.559728982165748 | 18.772173347122227 |
| Held-out common native-field PSNR dB | 18.559728982165748 | 17.53779528582299 |
| Peak allocated PyTorch bytes | 13286290432 | 2781309952 |
| Peak reserved PyTorch bytes | 18400411648 | 12190744576 |
| Geodesic warning calls | 0 | 0 |
| Geodesic failed-sample events | 0 | 0 |
| Tracer avoid_holes (false = boundary stop) | False | False |

Matched controls and initial model/RNG/pool/held-out receipts: True.
Identical camera metadata trajectory (not pixel content): True.

## native

Held-out camera quality: `{"native_field": {"mse": 0.013932437444415618, "psnr_db": 18.559728982165748, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.011033532209694386, "psnr_db": 19.57285432835686, "pixels": 3605, "values": 10815}, "heldout_right": {"mse": 0.01953595131635666, "psnr_db": 17.09165435660864, "pixels": 1865, "values": 5595}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh"}, "trained_backend": {"mse": 0.013932437444415618, "psnr_db": 18.559728982165748, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.011033532209694386, "psnr_db": 19.57285432835686, "pixels": 3605, "values": 10815}, "heldout_right": {"mse": 0.01953595131635666, "psnr_db": 17.09165435660864, "pixels": 1865, "values": 5595}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh"}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 13286290432, "reserved_bytes": 18400411648, "scope": "Training after initial gates, before held-out evaluation/forward latency; PyTorch allocator only"}`.
Density count-change steps (zero-based): `[]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 1024, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `205527616`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 40, "raster_seconds": 0.04010956734418869, "target_seconds": 0.03148323483765125, "raster_calls": 40, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `null` / `null`.
Kernel-count trajectory: `[{"step": 0, "before": 5000, "after": 5000}, {"step": 1, "before": 5000, "after": 5000}, {"step": 2, "before": 5000, "after": 5000}, {"step": 3, "before": 5000, "after": 5000}, {"step": 4, "before": 5000, "after": 5000}, {"step": 5, "before": 5000, "after": 5000}, {"step": 6, "before": 5000, "after": 5000}, {"step": 7, "before": 5000, "after": 5000}, {"step": 8, "before": 5000, "after": 5000}, {"step": 9, "before": 5000, "after": 5000}, {"step": 10, "before": 5000, "after": 5000}, {"step": 11, "before": 5000, "after": 5000}, {"step": 12, "before": 5000, "after": 5000}, {"step": 13, "before": 5000, "after": 5000}, {"step": 14, "before": 5000, "after": 5000}, {"step": 15, "before": 5000, "after": 5000}, {"step": 16, "before": 5000, "after": 5000}, {"step": 17, "before": 5000, "after": 5000}, {"step": 18, "before": 5000, "after": 5000}, {"step": 19, "before": 5000, "after": 5000}, {"step": 20, "before": 5000, "after": 5000}, {"step": 21, "before": 5000, "after": 5000}, {"step": 22, "before": 5000, "after": 5000}, {"step": 23, "before": 5000, "after": 5000}, {"step": 24, "before": 5000, "after": 5000}, {"step": 25, "before": 5000, "after": 5000}, {"step": 26, "before": 5000, "after": 5000}, {"step": 27, "before": 5000, "after": 5000}, {"step": 28, "before": 5000, "after": 5000}, {"step": 29, "before": 5000, "after": 5000}, {"step": 30, "before": 5000, "after": 5000}, {"step": 31, "before": 5000, "after": 5000}, {"step": 32, "before": 5000, "after": 5000}, {"step": 33, "before": 5000, "after": 5000}, {"step": 34, "before": 5000, "after": 5000}, {"step": 35, "before": 5000, "after": 5000}, {"step": 36, "before": 5000, "after": 5000}, {"step": 37, "before": 5000, "after": 5000}, {"step": 38, "before": 5000, "after": 5000}, {"step": 39, "before": 5000, "after": 5000}]`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 6.860941039398313 |
| seed_and_mesh_data_setup | 0.5624586138874292 |
| sampler_cache_setup | 1.87726672552526 |
| trainer_model_and_spectral_setup | 3.883115604519844 |
| controls_provenance_and_final_gpu_wait | 4.210593989118934 |
| Original-loop setup before initial receipt | 13.192994806915522 |
| Initial receipt and RGB/VJP gates | 10.077089671045542 |

## hybrid

Held-out camera quality: `{"native_field": {"mse": 0.017628707480318914, "psnr_db": 17.53779528582299, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.013721846044063568, "psnr_db": 18.62587457665834, "pixels": 3605, "values": 10815}, "heldout_right": {"mse": 0.025180576369166374, "psnr_db": 15.989343333590655, "pixels": 1865, "values": 5595}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh"}, "trained_backend": {"mse": 0.01326730353689635, "psnr_db": 18.772173347122227, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.010815859772264957, "psnr_db": 19.65938951998438, "pixels": 3605, "values": 10815}, "heldout_right": {"mse": 0.018005885183811188, "psnr_db": 17.445855235015234, "pixels": 1865, "values": 5595}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh"}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 2781309952, "reserved_bytes": 12190744576, "scope": "Training after initial gates, before held-out evaluation/forward latency; PyTorch allocator only"}`.
Density count-change steps (zero-based): `[]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 1024, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `205527616`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 40, "raster_seconds": 0.03944806568324566, "target_seconds": 0.030144643038511276, "raster_calls": 40, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `{"visible_pixels": 15256, "visible_triangles": 4288, "pixels_per_triangle": 3.5578358208955225, "screen_tiles": 256, "scope": "Most recent HKS camera frame; not a whole-run average"}` / `{"backend": "kernel_centric", "approximate": true, "support_hops": 16, "dynamic_topology_policy": "fresh_kernel_graph_each_forward", "source_count": 5000, "fixed_hop_lookup": true, "fixed_hop_bytes": 362700000, "discovered_pairs": 2640461, "retained_pairs": 304397, "maximum_face_support": 1254, "support_engine": "fused_graph_visibility", "influence_bound": "Fixed edge-hop truncation; no spectral conservativeness claim"}`.
Kernel-count trajectory: `[{"step": 0, "before": 5000, "after": 5000}, {"step": 1, "before": 5000, "after": 5000}, {"step": 2, "before": 5000, "after": 5000}, {"step": 3, "before": 5000, "after": 5000}, {"step": 4, "before": 5000, "after": 5000}, {"step": 5, "before": 5000, "after": 5000}, {"step": 6, "before": 5000, "after": 5000}, {"step": 7, "before": 5000, "after": 5000}, {"step": 8, "before": 5000, "after": 5000}, {"step": 9, "before": 5000, "after": 5000}, {"step": 10, "before": 5000, "after": 5000}, {"step": 11, "before": 5000, "after": 5000}, {"step": 12, "before": 5000, "after": 5000}, {"step": 13, "before": 5000, "after": 5000}, {"step": 14, "before": 5000, "after": 5000}, {"step": 15, "before": 5000, "after": 5000}, {"step": 16, "before": 5000, "after": 5000}, {"step": 17, "before": 5000, "after": 5000}, {"step": 18, "before": 5000, "after": 5000}, {"step": 19, "before": 5000, "after": 5000}, {"step": 20, "before": 5000, "after": 5000}, {"step": 21, "before": 5000, "after": 5000}, {"step": 22, "before": 5000, "after": 5000}, {"step": 23, "before": 5000, "after": 5000}, {"step": 24, "before": 5000, "after": 5000}, {"step": 25, "before": 5000, "after": 5000}, {"step": 26, "before": 5000, "after": 5000}, {"step": 27, "before": 5000, "after": 5000}, {"step": 28, "before": 5000, "after": 5000}, {"step": 29, "before": 5000, "after": 5000}, {"step": 30, "before": 5000, "after": 5000}, {"step": 31, "before": 5000, "after": 5000}, {"step": 32, "before": 5000, "after": 5000}, {"step": 33, "before": 5000, "after": 5000}, {"step": 34, "before": 5000, "after": 5000}, {"step": 35, "before": 5000, "after": 5000}, {"step": 36, "before": 5000, "after": 5000}, {"step": 37, "before": 5000, "after": 5000}, {"step": 38, "before": 5000, "after": 5000}, {"step": 39, "before": 5000, "after": 5000}]`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 11.362337270751595 |
| seed_and_mesh_data_setup | 0.573496175929904 |
| sampler_cache_setup | 2.0303831454366446 |
| trainer_model_and_spectral_setup | 3.816697124391794 |
| controls_provenance_and_final_gpu_wait | 4.231083147227764 |
| Original-loop setup before initial receipt | 13.344080099835992 |
| Initial receipt and RGB/VJP gates | 16.45745295099914 |

The original loop is inherited. Original optimization policies are the default; custom HKS policies are explicitly labeled when selected. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and original plots when enabled. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
