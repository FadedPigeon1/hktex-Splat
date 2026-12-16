# Native HKTex vs optimized HKS on teapot

One unprofiled run per backend on the same NVIDIA A100-PCIE-40GB, native first. Both used the same starting model, seed 0, 5,000 initial kernels, 128×128 images, 4 rotating views, 1,001 fresh nvdiffrast rasterizations, GPU texture targets, GGX lighting, original optimizers and original adaptive density policies. HKS used fused raster I/O, shared coefficients, spectral footprints with τ=0.01 and no filtered-weight floor. Both used the boundary-stop overlay.

The native arm evaluates the original pointwise HKTex field under matched camera supervision. This experiment measures the camera training loop, not the standalone HKTex surface-sampling experiment or a Mitsuba ray-traced workflow.

| Measurement | Native HKTex | Optimized HKS |
|---|---:|---:|
| Training interval (s) | 25.02802 | 13.53471 |
| Final 801 updates (s) | 17.52893 | 10.83269 |
| Mean warm update (ms) | 21.88381 | 13.52396 |
| Median forward only (ms) | 13.46259 | 10.591 |
| Held-out PSNR (dB) | 23.54189 | 23.35277 |
| heldout_left PSNR (dB) | 26.02486 | 25.18902 |
| heldout_right PSNR (dB) | 21.13384 | 21.34766 |
| Parameters evaluated by native field (dB) | 23.54189 | 23.27254 |
| Peak allocated (MiB) | 4369.91943 | 753.66162 |
| Peak reserved (MiB) | 7250.0 | 1436.0 |
| Final kernels | 3956 | 3734 |
| First recorded step after data loading (s) | 3.11708 | 0.05055 |
| Worker body incl. setup and evaluation (s) | 351.57816 | 123.53296 |

Native/HKS ratios were 1.849× for the training interval, 1.618× for warm training and 1.271× for forward only. HKS minus native PSNR was -0.189 dB.

The training interval starts after the initial verification and first batch preparation and ends before held-out evaluation. The warm window uses GPU synchronization after updates 200 and 1,001, including camera preparation, forward, backward, density and optimizer work. Forward only uses the median of five synchronized samples with visibility fixed. PSNR uses foreground-weighted linear radiance across two held-out views with peak 1. Peak memory uses PyTorch allocator statistics. Worker time excludes interpreter startup and some preloaded imports.

Initialization, recorded controls, source and asset preservation and camera metadata sequences were checked. Camera metadata hashes do not prove per-pixel identity. Each worker ran its initial checks. HKS uses the existing explicit approximation policy. Prior compiler cache warmth and adaptive density may affect these measurements.

- native strict gate True failed checks [] GPU operator gate None approximation accepted None full-field maximum absolute RGB error None
- native kernel count changes (update, before, after) [(1001, 5000, 3956)]
- hybrid strict gate False failed checks ['native_field_equivalence'] GPU operator gate True approximation accepted True full-field maximum absolute RGB error 1.043081283569336e-07
- hybrid kernel count changes (update, before, after) [(1001, 5000, 3734)]
