# Original HKTex versus HKS: full surface-sample training

Original UV surface samples for both; HKS work tiles are not camera pixels. Original optimise loop, configured importance sampling, density controllers and optimizers. Adaptive sampling and density decisions may diverge after learning diverges. No speedup claim is inferred from these experimental full-training records.

**Experimental adapter:** raw training/quality measurements only; no validated speedup claim. Full checkpoints and manifests are retained for verification.

| Job | Status |
|---|---|
| native_verify | complete |
| hybrid_verify | complete |
| native_train | complete |
| hybrid_train | complete |

| Metric | Original HKTex | HKS sample tiles |
|---|---:|---:|
| Completed updates | 1001 | 1001 |
| Final kernel count | 5000 | 5000 |
| Original optimise call seconds (includes setup/verification/plots) | 162.80148672591895 | 213.56616299320012 |
| Training interval seconds (see scope) | 35.82433224003762 | 91.42435308266431 |
| Complete process wall seconds | 221.54136869870126 | 279.9966500615701 |
| Worker body seconds (excludes interpreter entry/initial source scan) | 217.30417010001838 | 275.75402014516294 |
| Last sampled-batch loss | 0.01717524230480194 | 0.016952935606241226 |
| Held-out deployed surface PSNR dB | 22.50267790370256 | 22.545749348135704 |
| Held-out common native-field PSNR dB | 22.50267790370256 | 22.539304212917717 |
| Peak allocated PyTorch bytes | 5050563072 | 2173135360 |
| Peak reserved PyTorch bytes | 5217714176 | 3959422976 |

Matched controls and initial model/RNG/pool/held-out receipts: True.
Identical sampled-batch trajectory: False.

## native

Held-out surface quality: `{"native_field": {"mse": 0.005619946867227554, "psnr_db": 22.50267790370256, "exact_match": false}, "trained_backend": {"mse": 0.005619946867227554, "psnr_db": 22.50267790370256, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 5050563072, "reserved_bytes": 5217714176}`.
Density count-change steps (zero-based): `[400, 500, 600, 700, 800]`.

## hybrid

Held-out surface quality: `{"native_field": {"mse": 0.005572750233113766, "psnr_db": 22.539304212917717, "exact_match": false}, "trained_backend": {"mse": 0.005564486142247915, "psnr_db": 22.545749348135704, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 2173135360, "reserved_bytes": 3959422976}`.
Density count-change steps (zero-based): `[400, 500, 600, 700, 800]`.

The original loop and optimizers are inherited. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and final original plots. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Sources unchanged during workflow: True.
