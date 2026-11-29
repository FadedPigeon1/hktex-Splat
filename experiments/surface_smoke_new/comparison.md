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
| Completed updates | 4 | 4 |
| Final kernel count | 1000 | 1000 |
| Original optimise call seconds (includes setup/verification/plots) | 120.88164045289159 | 130.55717824585736 |
| Training interval seconds (see scope) | 2.7216404490172863 | 1.8417004197835922 |
| Complete process wall seconds | 183.96238966286182 | 195.27603997197002 |
| Worker body seconds (excludes interpreter entry/initial source scan) | 178.21062495745718 | 190.75604228209704 |
| Last sampled-batch loss | 0.5768957138061523 | 0.5769037008285522 |
| Held-out deployed surface PSNR dB | 7.449647585759869 | 7.449646866312312 |
| Held-out common native-field PSNR dB | 7.449647585759869 | 7.449653341344616 |
| Peak allocated PyTorch bytes | 4970088448 | 2074878976 |
| Peak reserved PyTorch bytes | 5010096128 | 3959422976 |

Matched controls and initial model/RNG/pool/held-out receipts: True.
Identical sampled-batch trajectory: True.

## native

Held-out surface quality: `{"native_field": {"mse": 0.17990168929100037, "psnr_db": 7.449647585759869, "exact_match": false}, "trained_backend": {"mse": 0.17990168929100037, "psnr_db": 7.449647585759869, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 4970088448, "reserved_bytes": 5010096128}`.
Density count-change steps (zero-based): `[]`.

## hybrid

Held-out surface quality: `{"native_field": {"mse": 0.17990145087242126, "psnr_db": 7.449653341344616, "exact_match": false}, "trained_backend": {"mse": 0.17990171909332275, "psnr_db": 7.449646866312312, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 2074878976, "reserved_bytes": 3959422976}`.
Density count-change steps (zero-based): `[]`.

The original loop and optimizers are inherited. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and final original plots. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Sources unchanged during workflow: True.
