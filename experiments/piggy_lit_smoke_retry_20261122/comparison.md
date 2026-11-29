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
Light/material controls: `{"ambient": 0.1, "direction": [0.3, 0.8, 0.6], "intensity": 3.0, "mode": "ggx", "roughness": 0.112565, "specular": 0.04}`.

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
Approximation accepted: `True`; initial PSNR drop dB: `-0.0089021093641799`.
Graph support missing native selected weight fraction: `0.10213661193847656`.
Native-candidate replay: {"samples": 1023, "candidate_ids_equal": true, "native_response_max_abs": 0.9983177781105042, "native_rgb_max_abs": 0.24290354549884796, "native_top_ids_equal": false, "operator_rgb_max_abs": 1.2516975402832031e-06, "operator_contributions": {"ordered_ids_equal": true, "membership_equal": true, "weights_by_source_close": true, "padding_valid": true, "rows_with_different_membership": 0, "max_weight_error_same_membership": 3.933906555175781e-06, "passed": true}, "operator_passed": true}.
Replay/native parameter VJPs all close: `False`.

**Boundary-stop experiment:** `avoid_holes=false` differs from the original default boundary policy. The table records the actual setting for each backend.


Final PSNR uses foreground-sample-weighted MSE across heldout_left, heldout_right. Per-view scores remain in result.json; initial gates and forward latency use the saved first view.

| Metric | Original HKTex | Kernel-centric HKS camera pixels |
|---|---:|---:|
| Completed updates | 4 | 4 |
| Final kernel count | 1000 | 1000 |
| Original optimise call seconds (includes setup/verification/plots) | 7.3765266463160515 | 11.388284999877214 |
| Training interval seconds (see scope) | 2.0433359052985907 | 0.13352488167583942 |
| Forward-only median seconds (fixed input visibility) | 0.006758347153663635 | 0.004956308752298355 |
| Complete process wall seconds | 27.42354228720069 | 31.74549575150013 |
| Worker body seconds (excludes interpreter entry/initial source scan) | 25.296047527343035 | 29.558786591514945 |
| Last sampled-batch loss | 0.29480594396591187 | 0.29446759819984436 |
| Held-out deployed camera PSNR dB | 12.005322237618275 | 11.999108693621192 |
| Held-out common native-field PSNR dB | 12.005322237618275 | 11.99995681509591 |
| Peak allocated PyTorch bytes | 2419952128 | 1347100160 |
| Peak reserved PyTorch bytes | 2476736512 | 2434793472 |
| Geodesic warning calls | 0 | 0 |
| Geodesic failed-sample events | 0 | 0 |
| Tracer avoid_holes (false = boundary stop) | False | False |

Matched controls and initial model/RNG/pool/held-out receipts: True.
Identical camera metadata trajectory (not pixel content): True.

## native

Held-out camera quality: `{"native_field": {"mse": 0.06301845858494441, "psnr_db": 12.005322237618275, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.02690069004893303, "psnr_db": 15.702365794548367, "pixels": 1148, "values": 3444}, "heldout_right": {"mse": 0.10698791593313217, "psnr_db": 9.706652722206446, "pixels": 943, "values": 2829}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh; linear radiance; PSNR reference peak=1", "reference_peak": 1.0}, "trained_backend": {"mse": 0.06301845858494441, "psnr_db": 12.005322237618275, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.02690069004893303, "psnr_db": 15.702365794548367, "pixels": 1148, "values": 3444}, "heldout_right": {"mse": 0.10698791593313217, "psnr_db": 9.706652722206446, "pixels": 943, "values": 2829}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh; linear radiance; PSNR reference peak=1", "reference_peak": 1.0}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 2419952128, "reserved_bytes": 2476736512, "scope": "Training after initial gates, before held-out evaluation/forward latency; PyTorch allocator only"}`.
Density count-change steps (zero-based): `[]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 844, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `2534736`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 4, "raster_seconds": 0.004853280261158943, "target_seconds": 0.008951617404818535, "raster_calls": 4, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `null` / `null`.
Kernel-count trajectory: `[{"step": 0, "before": 1000, "after": 1000}, {"step": 1, "before": 1000, "after": 1000}, {"step": 2, "before": 1000, "after": 1000}, {"step": 3, "before": 1000, "after": 1000}]`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 5.841595992445946 |
| seed_and_mesh_data_setup | 0.055467139929533005 |
| sampler_cache_setup | 0.4922718368470669 |
| trainer_model_and_spectral_setup | 2.3164591193199158 |
| controls_provenance_and_final_gpu_wait | 2.5371479354798794 |
| Original-loop setup before initial receipt | 0.09290987811982632 |
| Initial receipt and RGB/VJP gates | 5.240246552973986 |

## hybrid

Held-out camera quality: `{"native_field": {"mse": 0.06309636185566585, "psnr_db": 11.99995681509591, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.02693626657128334, "psnr_db": 15.69662598659449, "pixels": 1148, "values": 3444}, "heldout_right": {"mse": 0.10711734741926193, "psnr_db": 9.701401904344428, "pixels": 943, "values": 2829}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh; linear radiance; PSNR reference peak=1", "reference_peak": 1.0}, "trained_backend": {"mse": 0.06310868496988334, "psnr_db": 11.999108693621192, "exact_match": false, "per_view": {"heldout_left": {"mse": 0.026808995753526688, "psnr_db": 15.717194540839035, "pixels": 1148, "values": 3444}, "heldout_right": {"mse": 0.10729961097240448, "psnr_db": 9.694018526178729, "pixels": 943, "values": 2829}}, "scope": "Foreground-sample-weighted MSE across recorded held-out views of the same mesh; linear radiance; PSNR reference peak=1", "reference_peak": 1.0}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 1347100160, "reserved_bytes": 2434793472, "scope": "Training after initial gates, before held-out evaluation/forward latency; PyTorch allocator only"}`.
Density count-change steps (zero-based): `[]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda:0", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum", "device_interpolation": {"passed": true, "exact": true, "samples": 844, "scope": "First bounded device frame sample; not an exhaustive texel-boundary proof"}}`; fixed target GPU bytes: `2534736`.

Camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 4, "raster_seconds": 0.0045595355331897736, "target_seconds": 0.009102707728743553, "raster_calls": 4, "visibility_hits": 0, "visibility_invalidations": 0, "visibility_bytes": 0}`.
HKS prepared geometry builds/hits: `0 / 0`.
Most recent HKS frame workload/selector: `{"visible_pixels": 1640, "visible_triangles": 1630, "pixels_per_triangle": 1.0061349693251533, "screen_tiles": 64, "scope": "Most recent HKS camera frame; not a whole-run average"}` / `{"backend": "kernel_centric", "approximate": true, "support_hops": 16, "dynamic_topology_policy": "fresh_kernel_graph_each_forward", "source_count": 1000, "fixed_hop_lookup": true, "fixed_hop_bytes": 109295008, "discovered_pairs": 423004, "retained_pairs": 26689, "maximum_face_support": 34, "support_engine": "fused_graph_visibility", "influence_bound": "Fixed edge-hop truncation; no spectral conservativeness claim"}`.
Kernel-count trajectory: `[{"step": 0, "before": 1000, "after": 1000}, {"step": 1, "before": 1000, "after": 1000}, {"step": 2, "before": 1000, "after": 1000}, {"step": 3, "before": 1000, "after": 1000}]`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 6.319579247385263 |
| seed_and_mesh_data_setup | 0.0567157156765461 |
| sampler_cache_setup | 0.508549228310585 |
| trainer_model_and_spectral_setup | 2.2739694248884916 |
| controls_provenance_and_final_gpu_wait | 2.5203655641525984 |
| Original-loop setup before initial receipt | 0.10043719969689846 |
| Initial receipt and RGB/VJP gates | 11.154288975521922 |

The original loop is inherited. Original optimization policies are the default; custom HKS policies are explicitly labeled when selected. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and original plots when enabled. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
