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
| Completed updates | 601 | 601 |
| Final kernel count | 2744 | 1210 |
| Original optimise call seconds (includes setup/verification/plots) | 130.68764546886086 | 125.54491698369384 |
| Training interval seconds (see scope) | 20.159286435693502 | 24.31559332832694 |
| Complete process wall seconds | 162.5160304699093 | 158.49318779446185 |
| Worker body seconds (excludes interpreter entry/initial source scan) | 160.40171646885574 | 156.17745026387274 |
| Last sampled-batch loss | 0.022759703919291496 | 0.025007888674736023 |
| Held-out deployed surface PSNR dB | 19.90264266811522 | 19.948956020972197 |
| Held-out common native-field PSNR dB | 19.90264266811522 | 19.949026376176587 |
| Peak allocated PyTorch bytes | 4990244352 | 2198264320 |
| Peak reserved PyTorch bytes | 5028970496 | 4045406208 |
| Geodesic warning calls | 0 | 0 |
| Geodesic failed-sample events | 0 | 0 |
| Tracer avoid_holes (false = boundary stop) | False | False |

Matched controls and initial model/RNG/pool/held-out receipts: True.
Identical sampled-batch trajectory: False.

## native

Held-out surface quality: `{"native_field": {"mse": 0.010226705111563206, "psnr_db": 19.90264266811522, "exact_match": false}, "trained_backend": {"mse": 0.010226705111563206, "psnr_db": 19.90264266811522, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 4990244352, "reserved_bytes": 5028970496}`.
Density count-change steps (zero-based): `[400, 500, 600]`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 12.080096047371626 |
| seed_and_mesh_data_setup | 0.5452912729233503 |
| sampler_cache_setup | 2.300366759300232e-06 |
| trainer_model_and_spectral_setup | 3.918629016727209 |
| controls_provenance_and_final_gpu_wait | 4.233902672305703 |
| Original-loop setup before initial receipt | 89.55512289702892 |
| Initial receipt and RGB/VJP gates | 20.973176151514053 |

## hybrid

Held-out surface quality: `{"native_field": {"mse": 0.010118062607944012, "psnr_db": 19.949026376176587, "exact_match": false}, "trained_backend": {"mse": 0.010118226520717144, "psnr_db": 19.948956020972197, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 2198264320, "reserved_bytes": 4045406208}`.
Density count-change steps (zero-based): `[400, 600]`.

Startup wall scopes (include CPU work and any waits, not GPU kernel durations):

| Startup scope | Seconds |
|---|---:|
| imports_cuda_config | 12.167950814589858 |
| seed_and_mesh_data_setup | 0.5629768241196871 |
| sampler_cache_setup | 1.8458813428878784e-06 |
| trainer_model_and_spectral_setup | 3.3586083706468344 |
| controls_provenance_and_final_gpu_wait | 4.2200125232338905 |
| Original-loop setup before initial receipt | 76.59929723851383 |
| Initial receipt and RGB/VJP gates | 24.62994890473783 |

The original loop is inherited. Original optimization policies are the default; custom HKS policies are explicitly labeled when selected. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and original plots when enabled. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
