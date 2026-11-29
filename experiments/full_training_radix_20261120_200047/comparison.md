# Original HKTex versus HKS: full surface-sample training

Original UV surface samples for both; HKS work tiles are not camera pixels. Original optimise loop, configured importance sampling, density controllers and optimizers. Adaptive sampling and density decisions may diverge after learning diverges. No speedup claim is inferred from these experimental full-training records.

HKS fixed sampling-probability cache: `True`; training plots: `False`.

Tiled selector merge: `radix`.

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
| Original optimise call seconds (includes setup/verification/plots) | 242.5990633778274 | 331.8169738408178 |
| Training interval seconds (see scope) | 135.14691888913512 | 215.7067023459822 |
| Complete process wall seconds | 275.46189134567976 | 381.75689938664436 |
| Worker body seconds (excludes interpreter entry/initial source scan) | 273.12106820754707 | 369.6882141698152 |
| Last sampled-batch loss | 0.012707977555692196 | 0.012219186872243881 |
| Held-out deployed surface PSNR dB | 23.829742241746104 | 23.916100529989084 |
| Held-out common native-field PSNR dB | 23.829742241746104 | 23.90849562403668 |
| Peak allocated PyTorch bytes | 5049948672 | 2204101632 |
| Peak reserved PyTorch bytes | 5238685696 | 3959422976 |
| Geodesic warning calls | 0 | 0 |
| Geodesic failed-sample events | 0 | 0 |
| Tracer avoid_holes (false = boundary stop) | False | False |

Matched controls and initial model/RNG/pool/held-out receipts: True.
Identical sampled-batch trajectory: False.

## native

Held-out surface quality: `{"native_field": {"mse": 0.0041402424685657024, "psnr_db": 23.829742241746104, "exact_match": false}, "trained_backend": {"mse": 0.0041402424685657024, "psnr_db": 23.829742241746104, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 5049948672, "reserved_bytes": 5238685696}`.
Density count-change steps (zero-based): `[400, 500, 600, 700, 800]`.

## hybrid

Held-out surface quality: `{"native_field": {"mse": 0.004065841436386108, "psnr_db": 23.90849562403668, "exact_match": false}, "trained_backend": {"mse": 0.004058727994561195, "psnr_db": 23.916100529989084, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 2204101632, "reserved_bytes": 3959422976}`.
Density count-change steps (zero-based): `[400, 500, 600, 700, 800]`.

The original loop and optimizers are inherited. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and final original plots. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
