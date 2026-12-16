# Original Mitsuba HKTex versus lit HKS training

Shared fixed-camera, object-foreground Mitsuba targets without a ground plane. Quality scores use only foreground pixels with verified projection, face and hit position agreement. Native retains its ray integrator and optimizer loop. HKS freshly rasterizes with mitsuba-environment lighting. Training times include synchronization and first-update compilation. Target generation and held-out evaluations are timed separately.

Both arms cycle through the same shuffled foreground pixels and scale the author’s epoch-based learning-rate schedule to the requested number of optimizer updates.

Camera protocol: author-orbit. See camera_sequence.json for the sampled poses.
Common setup and target generation: 91.977 s.
Held-out target: 20 dB (linear RGB clipped to [0, 1]).

| Method | Updates | Training (s) | Evaluation (s) | Final PSNR (dB) | First observed target (s) | Final kernels |
|---|---:|---:|---:|---:|---:|---:|
| Original Mitsuba HKTex | 8 | 11.789 | 95.553 | 7.439 | Unreached | 1000 |
| Lit HKS | 8 | 0.280 | 4.523 | 7.472 | Unreached | 1000 |

Target crossings are observed at evaluation checkpoints. See metrics.json for the trajectory and kernel counts.

### Density changes

| Method | Update | Kernels before | Kernels after |
|---|---:|---:|---:|
### Held-out views

| Method | View | PSNR (dB) | Pixels | Forward (s) |
|---|---|---:|---:|---:|
| Original Mitsuba HKTex | orbit_heldout_00 | 7.497 | 10654 | 8.3974 |
| Original Mitsuba HKTex | orbit_heldout_01 | 7.322 | 5139 | 4.1866 |
| Lit HKS | orbit_heldout_00 | 7.550 | 10654 | 0.0117 |
| Lit HKS | orbit_heldout_01 | 7.315 | 5139 | 0.0087 |

### Foreground coverage

| View | Raster pixels | Shared hits | Aligned pixels | Distinct sampled pixels |
|---|---:|---:|---:|---:|
| orbit_train_00 | 8948 | 8944 | 8523 | 256 |
| orbit_train_01 | 8199 | 8196 | 7665 | 256 |
| orbit_train_02 | 12209 | 12206 | 11705 | 256 |
| orbit_train_03 | 11446 | 11441 | 10860 | 256 |
| orbit_heldout_00 | 11193 | 11186 | 10654 | 10654 |
| orbit_heldout_01 | 5562 | 5561 | 5139 | 5139 |

### Peak PyTorch memory for training and evaluation

| Method | Allocated (GiB) | Reserved (GiB) |
|---|---:|---:|
| Original Mitsuba HKTex | 3.452 | 3.701 |
| Lit HKS | 3.832 | 7.318 |

Mitsuba, Dr.Jit and OptiX allocations are outside the PyTorch memory counters.

### Final full-image metrics using the authors’ metric functions

Computed on the complete held-out 8-bit sRGB images, including background. Mitsuba uses the original tiled renderer and OptiX denoiser. These scores use a different pixel domain and color space from the training curve.

| Method | MSE | PSNR (dB) | SSIM | MS-SSIM | LPIPS ↓ | Final render (s) | PT (KiB) | NPZ (KiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original Mitsuba HKTex | 0.017551 | 17.557 | 0.8839 | 0.8248 | 0.1217 | 1.660 | 1793.7 | 23.3 |
| Lit HKS | 0.018836 | 17.250 | 0.8767 | 0.8199 | 0.1381 | 0.021 | 1793.7 | 23.4 |

Render time covers the held-out views after renderer and KNN setup. Setup, target rendering, and image-metric time are reported separately in metrics.json.
