# Original HKTex versus HKS: full surface-sample training

Original UV surface samples for both; HKS work tiles are not camera pixels. Original optimise loop, configured importance sampling, density controllers and optimizers. Adaptive sampling and density decisions may diverge after learning diverges. No speedup claim is inferred from these experimental full-training records.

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
| Original optimise call seconds (includes setup/verification/plots) | 238.14621014520526 | 451.34064247086644 |
| Training interval seconds (see scope) | 141.19178389012814 | 338.2477970980108 |
| Complete process wall seconds | 269.9798541665077 | 573.4632853548974 |
| Worker body seconds (excludes interpreter entry/initial source scan) | 267.90168532915413 | 531.0593022666872 |
| Last sampled-batch loss | 0.012053399346768856 | 0.012884259223937988 |
| Held-out deployed surface PSNR dB | 23.877653319342464 | 23.83040220083826 |
| Held-out common native-field PSNR dB | 23.877653319342464 | 23.818452020380086 |
| Peak allocated PyTorch bytes | 5050563072 | 2173166592 |
| Peak reserved PyTorch bytes | 5217714176 | 3959422976 |
| Geodesic warning calls | 0 | 0 |
| Geodesic failed-sample events | 0 | 0 |
| Tracer avoid_holes (false = boundary stop) | False | False |

Matched controls and initial model/RNG/pool/held-out receipts: True.
Identical sampled-batch trajectory: False.

## native

Held-out surface quality: `{"native_field": {"mse": 0.004094818606972694, "psnr_db": 23.877653319342464, "exact_match": false}, "trained_backend": {"mse": 0.004094818606972694, "psnr_db": 23.877653319342464, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 5050563072, "reserved_bytes": 5217714176}`.
Density count-change steps (zero-based): `[400, 500, 600, 700, 800]`.

## hybrid

Held-out surface quality: `{"native_field": {"mse": 0.004151019733399153, "psnr_db": 23.818452020380086, "exact_match": false}, "trained_backend": {"mse": 0.00413961336016655, "psnr_db": 23.83040220083826, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 2173166592, "reserved_bytes": 3959422976}`.
Density count-change steps (zero-based): `[400, 500, 600, 700, 800]`.

The original loop and optimizers are inherited. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and final original plots. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
