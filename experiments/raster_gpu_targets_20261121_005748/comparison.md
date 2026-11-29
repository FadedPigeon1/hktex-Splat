# Original HKTex versus HKS: rasterized camera training

Rasterized camera pixels for both; fresh triangles/visibility each frame; real screen tiles; no importance pool. Inherited original optimisation loop; native density/optimizers stay original. Requested HKS policies are recorded explicitly. Adaptive sampling and density decisions may diverge after learning diverges. No speedup claim is inferred from these experimental full-training records.

HKS fixed sampling-probability cache: `False`; training plots: `False`.

Tiled selector merge: `row-radix`.

Surface adapter: `direct`.

**Explicit shared camera initialization:** native initial positions/face IDs and associated residual/mean colors are copied before any update. All other model fields, RNG, evaluation and fixed assets must match. Rejected proposals are retained.

Fresh CPU triangle rasterization per frame, actual camera pixel tiles, image-space texture loss, adaptive density and original-loop optimization. No surface importance pool. Unlit RGB; no material shading. Held-out quality uses heldout_left.

Shared target sampling: `gpu`. GPU target times measure host work/enqueue; synchronized whole-run times include completion.

**DIAGNOSTIC / UNVALIDATED:** bounded render variation is allowed. Strict failures and diagnostic acceptance remain recorded. No validated performance or numerical-equivalence claim.

**Experimental adapter:** raw training/quality measurements only; no validated speedup claim. Full checkpoints and manifests are retained for verification.

| Job | Status |
|---|---|
| native_verify | complete |
| hybrid_verify | complete |
| native_train | complete |
| hybrid_train | complete |

**Boundary-stop experiment:** `avoid_holes=false` differs from the original default boundary policy. The table records the actual setting for each backend.


| Metric | Original HKTex | HKS camera pixels |
|---|---:|---:|
| Completed updates | 601 | 601 |
| Final kernel count | 2536 | 2548 |
| Original optimise call seconds (includes setup/verification/plots) | 88.30288801714778 | 108.35563524439931 |
| Training interval seconds (see scope) | 51.07635228149593 | 61.163599817082286 |
| Complete process wall seconds | 128.93373737856746 | 168.9667320586741 |
| Worker body seconds (excludes interpreter entry/initial source scan) | 125.78651140630245 | 166.26369982212782 |
| Last sampled-batch loss | 0.0057493094354867935 | 0.005562744103372097 |
| Held-out deployed camera PSNR dB | 18.992946772476714 | 19.204675441347792 |
| Held-out common native-field PSNR dB | 18.99281430094842 | 19.179683655065656 |
| Peak allocated PyTorch bytes | 4989136384 | 2320791552 |
| Peak reserved PyTorch bytes | 9693036544 | 9705619456 |
| Geodesic warning calls | 0 | 0 |
| Geodesic failed-sample events | 0 | 0 |
| Tracer avoid_holes (false = boundary stop) | False | False |

Matched controls and initial model/RNG/pool/held-out receipts: True.
Identical sampled-batch trajectory: True.

## native

Held-out camera quality: `{"native_field": {"mse": 0.012610101141035557, "psnr_db": 18.99281430094842, "exact_match": false}, "trained_backend": {"mse": 0.01260971650481224, "psnr_db": 18.992946772476714, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 4989136384, "reserved_bytes": 9693036544}`.
Density count-change steps (zero-based): `[400, 500, 600]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum"}`; fixed target GPU bytes: `201327616`.

Fresh camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 601, "raster_seconds": 36.321406185626984, "target_seconds": 0.590151946991682}`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 17.694064838811755 |
| seed_and_mesh_data_setup | 0.5829966124147177 |
| sampler_cache_setup | 2.5096209086477757 |
| trainer_model_and_spectral_setup | 3.783739272505045 |
| controls_provenance_and_final_gpu_wait | 4.24231494218111 |
| Original-loop setup before initial receipt | 15.493132861331105 |
| Initial receipt and RGB/VJP gates | 21.733327459543943 |

## hybrid

Held-out camera quality: `{"native_field": {"mse": 0.012079018168151379, "psnr_db": 19.179683655065656, "exact_match": false}, "trained_backend": {"mse": 0.01200970821082592, "psnr_db": 19.204675441347792, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 2320791552, "reserved_bytes": 9705619456}`.
Density count-change steps (zero-based): `[400, 500, 600]`.

Target lookup validation: `{"passed": true, "exact": true, "materials": 1, "device": "cuda", "scope": "Setup nearest-texel lookup check; UV interpolation remains the original NumPy einsum"}`; fixed target GPU bytes: `201327616`.

Fresh camera dataset raster/target preparation totals (host wall, including first training frame): `{"frames": 601, "raster_seconds": 36.475023329257965, "target_seconds": 0.6495619416236877}`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 16.41978481411934 |
| seed_and_mesh_data_setup | 0.5762010589241982 |
| sampler_cache_setup | 2.529138673096895 |
| trainer_model_and_spectral_setup | 3.865537879988551 |
| controls_provenance_and_final_gpu_wait | 4.253124210983515 |
| Original-loop setup before initial receipt | 15.27293018437922 |
| Initial receipt and RGB/VJP gates | 31.91901141963899 |

The original loop is inherited. Original optimization policies are the default; custom HKS policies are explicitly labeled when selected. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and original plots when enabled. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
