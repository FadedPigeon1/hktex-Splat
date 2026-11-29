# Original HKTex versus HKS: full surface-sample training

Original UV surface samples for both; HKS work tiles are not camera pixels. Original optimise loop, configured importance sampling, density controllers and optimizers. Adaptive sampling and density decisions may diverge after learning diverges. No speedup claim is inferred from these experimental full-training records.

HKS fixed sampling-probability cache: `False`; training plots: `False`.

Tiled selector merge: `row-radix`.

Surface adapter: `direct`.

**Explicit shared placement:** all workers use the first original kernel positions/face IDs. Other model fields, RNG, sample pool and held-out batch must match exactly; placement receipts and any rejected local placement proposals are retained.

**Experimental adapter:** raw training/quality measurements only; no validated speedup claim. Full checkpoints and manifests are retained for verification.

| Job | Status |
|---|---|
| native_verify | complete |
| hybrid_verify | complete |
| native_train | complete |
| hybrid_train | complete |

**Boundary-stop experiment:** `avoid_holes=false` differs from the original default boundary policy. The table records the actual setting for each backend.


| Metric | Original HKTex | HKS sample tiles |
|---|---:|---:|
| Completed updates | 5000 | 5000 |
| Final kernel count | 5000 | 5000 |
| Original optimise call seconds (includes setup/verification/plots) | 230.26901344768703 | 337.43092901818454 |
| Training interval seconds (see scope) | 135.36584508046508 | 229.2070954348892 |
| Complete process wall seconds | 264.2611898519099 | 394.3451863434166 |
| Worker body seconds (excludes interpreter entry/initial source scan) | 261.5136632900685 | 379.7930909693241 |
| Last sampled-batch loss | 0.012832969427108765 | 0.011780976317822933 |
| Held-out deployed surface PSNR dB | 23.929270814261837 | 23.912783320822083 |
| Held-out common native-field PSNR dB | 23.929270814261837 | 23.897293262758772 |
| Peak allocated PyTorch bytes | 5049948672 | 2380425728 |
| Peak reserved PyTorch bytes | 5238685696 | 4143972352 |
| Geodesic warning calls | 0 | 0 |
| Geodesic failed-sample events | 0 | 0 |
| Tracer avoid_holes (false = boundary stop) | False | False |

Matched controls and initial model/RNG/pool/held-out receipts: True.
Identical sampled-batch trajectory: False.

## native

Held-out surface quality: `{"native_field": {"mse": 0.0040464382618665695, "psnr_db": 23.929270814261837, "exact_match": false}, "trained_backend": {"mse": 0.0040464382618665695, "psnr_db": 23.929270814261837, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 5049948672, "reserved_bytes": 5238685696}`.
Density count-change steps (zero-based): `[400, 500, 600, 700, 800]`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 12.877239698544145 |
| seed_and_mesh_data_setup | 0.5498563554137945 |
| sampler_cache_setup | 3.3080577850341797e-06 |
| trainer_model_and_spectral_setup | 3.7284053284674883 |
| controls_provenance_and_final_gpu_wait | 4.413848714902997 |
| Original-loop setup before initial receipt | 72.26145370677114 |
| Initial receipt and RGB/VJP gates | 22.64164001494646 |

## hybrid

Held-out surface quality: `{"native_field": {"mse": 0.004076342564076185, "psnr_db": 23.897293262758772, "exact_match": false}, "trained_backend": {"mse": 0.004061829298734665, "psnr_db": 23.912783320822083, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 2380425728, "reserved_bytes": 4143972352}`.
Density count-change steps (zero-based): `[400, 500, 600, 700, 800]`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 18.06944919191301 |
| seed_and_mesh_data_setup | 0.5755421817302704 |
| sampler_cache_setup | 3.2186508178710938e-06 |
| trainer_model_and_spectral_setup | 3.357045952230692 |
| controls_provenance_and_final_gpu_wait | 4.253102587535977 |
| Original-loop setup before initial receipt | 74.29913669638336 |
| Initial receipt and RGB/VJP gates | 33.92461794055998 |

The original loop and optimizers are inherited. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and original plots when enabled. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
