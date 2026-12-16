# HKS footprint optimization on teapot

The baseline is the previous shared-layout HKS implementation. This experiment does not compare training with native HKTex.

One sequential run per version on the same A100, seed 0, 128×128, GGX, four training views, 5,000 starting kernels, original density and optimization policies, τ = 0.01, weight floor 0. Source hashes, initial state, sampler, evaluation and camera metadata sequence were checked. Both performed 1,001 fresh rasterizations. The training interval excludes process startup, initial verification and held-out evaluation. The warm interval uses a synchronized clock after updates 200 and 1,001 and includes the next 801 camera batches, rendering, gradients, density and optimizer work. Forward-only timings use held-out visibility.

| Measurement | Previous HKS | Updated HKS |
|---|---:|---:|
| Training interval (s) | 16.90331 | 13.4632 |
| Final 801 updates (s) | 13.53554 | 10.76581 |
| Mean per warm update (ms) | 16.89831 | 13.44046 |
| Forward-only median (ms) | 12.83438 | 10.60181 |
| Held-out HKS PSNR (dB) | 23.14727 | 24.04939 |
| Native evaluation of HKS parameters (dB) | 23.07873 | 23.98791 |
| Peak allocated MiB | 764.71875 | 753.66943 |
| Peak reserved MiB | 1446.0 | 1436.0 |
| Final kernels | 3744 | 3745 |

The previous/updated training interval ratio was 1.256×. The warm ratio was 1.257×. These are single-run measurements on one mesh and exclude verification overhead. Cache warmth, first-use stalls and adaptive training can affect results.

- baseline GPU operator checks passed. Full-field maximum absolute RGB error 1.04e-07. Failed strict checks ['native_field_equivalence']. Count changes (update, before, after) [(1001, 5000, 3744)].
- optimized GPU operator checks passed. Full-field maximum absolute RGB error 1.04e-07. Failed strict checks ['native_field_equivalence']. Count changes (update, before, after) [(1001, 5000, 3745)].

See edges.log for exact old/new GPU checks for per-pixel records, RGB, top-30 outputs, and segmented gradients. The positive-floor TF32 check used synthetic near-coincident embeddings. The training comparison used zero weight floor. No claim of exact equivalence to native HKTex or all-kernel gradients is made.

