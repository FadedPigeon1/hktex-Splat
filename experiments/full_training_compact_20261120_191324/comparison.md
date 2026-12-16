# Original HKTex versus HKS: full surface-sample training

Original UV surface samples for both; HKS work tiles are not camera pixels. Original optimise loop, configured importance sampling, density controllers and optimizers. Adaptive sampling and density decisions may diverge after learning diverges. No speedup claim is inferred from these experimental full-training records.

Tiled selector merge: `compact`.

Surface adapter: `aggressive`.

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
| Original optimise call seconds (includes setup/verification/plots) | 242.2210749592632 | 318.4388084728271 |
| Training interval seconds (see scope) | 133.00055901147425 | 217.74411194771528 |
| Complete process wall seconds | 272.0674141943455 | 358.50279554352164 |
| Worker body seconds (excludes interpreter entry/initial source scan) | 269.93178271502256 | 350.55320361442864 |
| Last sampled-batch loss | 0.011960878036916256 | 0.01237812265753746 |
| Held-out deployed surface PSNR dB | 23.864830942029883 | 23.891226523083038 |
| Held-out common native-field PSNR dB | 23.864830942029883 | 23.88752678623969 |
| Peak allocated PyTorch bytes | 5049948672 | 2204244992 |
| Peak reserved PyTorch bytes | 5238685696 | 3959422976 |
| Geodesic warning calls | 0 | 0 |
| Geodesic failed-sample events | 0 | 0 |
| Tracer avoid_holes (false = boundary stop) | False | False |

Matched controls and initial model/RNG/pool/held-out receipts: True.
Identical sampled-batch trajectory: False.

## native

Held-out surface quality: `{"native_field": {"mse": 0.004106926266103983, "psnr_db": 23.864830942029883, "exact_match": false}, "trained_backend": {"mse": 0.004106926266103983, "psnr_db": 23.864830942029883, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 5049948672, "reserved_bytes": 5238685696}`.
Density count-change steps (zero-based): `[400, 500, 600, 700, 800]`.

## hybrid

Held-out surface quality: `{"native_field": {"mse": 0.004085519816726446, "psnr_db": 23.88752678623969, "exact_match": false}, "trained_backend": {"mse": 0.00408204086124897, "psnr_db": 23.891226523083038, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 2204244992, "reserved_bytes": 3959422976}`.
Density count-change steps (zero-based): `[400, 500, 600, 700, 800]`.

The original loop and optimizers are inherited. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and final original plots. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
