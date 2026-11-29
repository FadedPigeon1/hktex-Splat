# Original HKTex versus HKS: full surface-sample training

Original UV surface samples for both; HKS work tiles are not camera pixels. Original optimise loop and importance sampling; native density/optimizers stay original. Requested HKS policies are recorded explicitly. Adaptive sampling and density decisions may diverge after learning diverges. No speedup claim is inferred from these experimental full-training records.

HKS fixed sampling-probability cache: `False`; training plots: `False`.

Tiled selector merge: `row-radix`.

Surface adapter: `direct`.

**Explicit shared placement:** all workers use the first original kernel positions/face IDs. Other model fields, RNG, sample pool and held-out batch must match exactly; placement receipts and any rejected local placement proposals are retained.

**Custom HKS training experiment:** native uses original policies; HKS uses requested density/optimizer policies. This does not isolate renderer speed.
Requested HKS density: `hks`; optimizer: `hks`.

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
| Final kernel count | 5000 | 4581 |
| Original optimise call seconds (includes setup/verification/plots) | 246.4775791298598 | 327.65088769234717 |
| Training interval seconds (see scope) | 134.32745246775448 | 206.92469040118158 |
| Complete process wall seconds | 285.9297664090991 | 376.1269651930779 |
| Worker body seconds (excludes interpreter entry/initial source scan) | 283.4047416932881 | 363.51622358337045 |
| Last sampled-batch loss | 0.011316513642668724 | 0.01760128140449524 |
| Held-out deployed surface PSNR dB | 23.857077295243357 | 22.389056015609214 |
| Held-out common native-field PSNR dB | 23.857077295243357 | 22.230272110776646 |
| Peak allocated PyTorch bytes | 5049948672 | 2334947328 |
| Peak reserved PyTorch bytes | 5238685696 | 4104126464 |
| Geodesic warning calls | 0 | 0 |
| Geodesic failed-sample events | 0 | 0 |
| Tracer avoid_holes (false = boundary stop) | False | False |

Matched controls and initial model/RNG/pool/held-out receipts: True.
Identical sampled-batch trajectory: False.

## native

Held-out surface quality: `{"native_field": {"mse": 0.004114265087991953, "psnr_db": 23.857077295243357, "exact_match": false}, "trained_backend": {"mse": 0.004114265087991953, "psnr_db": 23.857077295243357, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 5049948672, "reserved_bytes": 5238685696}`.
Density count-change steps (zero-based): `[400, 500, 600, 700, 800]`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 18.857480416074395 |
| seed_and_mesh_data_setup | 0.565035093575716 |
| sampler_cache_setup | 1.7993152141571045e-06 |
| trainer_model_and_spectral_setup | 3.1761181596666574 |
| controls_provenance_and_final_gpu_wait | 4.397901484742761 |
| Original-loop setup before initial receipt | 89.06266483478248 |
| Initial receipt and RGB/VJP gates | 23.087383270263672 |

## hybrid

Held-out surface quality: `{"native_field": {"mse": 0.005983741022646427, "psnr_db": 22.230272110776646, "exact_match": false}, "trained_backend": {"mse": 0.005768918432295322, "psnr_db": 22.389056015609214, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 2334947328, "reserved_bytes": 4104126464}`.
Density count-change steps (zero-based): `[400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400, 2600, 2800, 3000, 3200, 3400]`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 15.15385472215712 |
| seed_and_mesh_data_setup | 0.548195842653513 |
| sampler_cache_setup | 1.7061829566955566e-06 |
| trainer_model_and_spectral_setup | 3.2363963294774294 |
| controls_provenance_and_final_gpu_wait | 4.23403886705637 |
| Original-loop setup before initial receipt | 88.96222961880267 |
| Initial receipt and RGB/VJP gates | 31.76391645334661 |

The original loop is inherited. Original optimization policies are the default; custom HKS policies are explicitly labeled when selected. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and original plots when enabled. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
