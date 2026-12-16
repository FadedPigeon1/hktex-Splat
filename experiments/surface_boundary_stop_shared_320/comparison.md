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
| Completed updates | 320 | 320 |
| Final kernel count | 1000 | 1000 |
| Original optimise call seconds (includes setup/verification/plots) | 115.62793341400175 | 120.09467279399905 |
| Training interval seconds (see scope) | 8.938564516000042 | 11.811286160002055 |
| Complete process wall seconds | 146.57859036099762 | 154.3706655290007 |
| Worker body seconds (excludes interpreter entry/initial source scan) | 144.46852779000255 | 152.3758024130002 |
| Last sampled-batch loss | 0.03281893953680992 | 0.03304024413228035 |
| Held-out deployed surface PSNR dB | 19.848025813478934 | 19.914597731745246 |
| Held-out common native-field PSNR dB | 19.848025813478934 | 19.91463739115054 |
| Peak allocated PyTorch bytes | 4970088448 | 2076720128 |
| Peak reserved PyTorch bytes | 5010096128 | 3959422976 |
| Geodesic warning calls | 0 | 0 |
| Geodesic failed-sample events | 0 | 0 |
| Tracer avoid_holes (false = boundary stop) | False | False |

Matched controls and initial model/RNG/pool/held-out receipts: True.
Identical sampled-batch trajectory: True.

## native

Held-out surface quality: `{"native_field": {"mse": 0.010356128215789795, "psnr_db": 19.848025813478934, "exact_match": false}, "trained_backend": {"mse": 0.010356128215789795, "psnr_db": 19.848025813478934, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 4970088448, "reserved_bytes": 5010096128}`.
Density count-change steps (zero-based): `[]`.

## hybrid

Held-out surface quality: `{"native_field": {"mse": 0.010198499076068401, "psnr_db": 19.91463739115054, "exact_match": false}, "trained_backend": {"mse": 0.010198592208325863, "psnr_db": 19.914597731745246, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 2076720128, "reserved_bytes": 3959422976}`.
Density count-change steps (zero-based): `[]`.

The original loop and optimizers are inherited. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and final original plots. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
