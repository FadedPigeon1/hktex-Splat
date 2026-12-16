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
| Completed updates | 1001 | 1001 |
| Final kernel count | 5000 | 5000 |
| Original optimise call seconds (includes setup/verification/plots) | 230.82126129046082 | 199.26232081651688 |
| Training interval seconds (see scope) | 39.10312782227993 | 87.29255757294595 |
| Complete process wall seconds | 443.0521436408162 | 312.641849020496 |
| Worker body seconds (excludes interpreter entry/initial source scan) | 426.64149550534785 | 308.9323637634516 |
| Last sampled-batch loss | 0.01641077920794487 | 0.016514286398887634 |
| Held-out deployed surface PSNR dB | 22.55644647482879 | 22.567861823422213 |
| Held-out common native-field PSNR dB | 22.55644647482879 | 22.562535110118848 |
| Peak allocated PyTorch bytes | 5050563072 | 2173190656 |
| Peak reserved PyTorch bytes | 5217714176 | 3959422976 |
| Geodesic warning calls | 0 | 0 |
| Geodesic failed-sample events | 0 | 0 |
| Tracer avoid_holes (false = boundary stop) | False | False |

Matched controls and initial model/RNG/pool/held-out receipts: True.
Identical sampled-batch trajectory: False.

## native

Held-out surface quality: `{"native_field": {"mse": 0.00555079709738493, "psnr_db": 22.55644647482879, "exact_match": false}, "trained_backend": {"mse": 0.00555079709738493, "psnr_db": 22.55644647482879, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 5050563072, "reserved_bytes": 5217714176}`.
Density count-change steps (zero-based): `[400, 500, 600, 700, 800]`.

## hybrid

Held-out surface quality: `{"native_field": {"mse": 0.00554302055388689, "psnr_db": 22.562535110118848, "exact_match": false}, "trained_backend": {"mse": 0.005536226090043783, "psnr_db": 22.567861823422213, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 2173190656, "reserved_bytes": 3959422976}`.
Density count-change steps (zero-based): `[400, 500, 600, 700, 800]`.

The original loop and optimizers are inherited. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and final original plots. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
