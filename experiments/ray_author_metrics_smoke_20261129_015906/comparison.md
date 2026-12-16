# Original Mitsuba HKTex versus lit HKS training

Shared fixed-camera, object-foreground Mitsuba targets without a ground plane. Quality scores use only foreground pixels with verified projection, face and hit position agreement. Native retains its ray integrator and optimizer loop. HKS freshly rasterizes with mitsuba-environment lighting. Training times include synchronization and first-update compilation. Target generation and held-out evaluations are timed separately.

Both arms cycle through the same shuffled foreground pixels and scale the author’s epoch-based learning-rate schedule to the requested number of optimizer updates.

Common setup and target generation: 123.900 s.
Held-out target: 20 dB (linear RGB clipped to [0, 1]).

| Method | Updates | Training (s) | Evaluation (s) | Final PSNR (dB) | First observed target (s) | Final kernels |
|---|---:|---:|---:|---:|---:|---:|
| Original Mitsuba HKTex | 8 | 11.796 | 109.345 | 6.945 | Unreached | 1000 |
| Lit HKS | 8 | 1.646 | 4.579 | 7.026 | Unreached | 1000 |

Target crossings are observed at evaluation checkpoints. See metrics.json for the trajectory and kernel counts.

### Density changes

| Method | Update | Kernels before | Kernels after |
|---|---:|---:|---:|
### Held-out views

| Method | View | PSNR (dB) | Pixels | Forward (s) |
|---|---|---:|---:|---:|
| Original Mitsuba HKTex | heldout_left | 7.472 | 13867 | 10.7810 |
| Original Mitsuba HKTex | heldout_right | 6.053 | 6952 | 5.4735 |
| Lit HKS | heldout_left | 7.558 | 13867 | 0.0137 |
| Lit HKS | heldout_right | 6.126 | 6952 | 0.0101 |

### Foreground coverage

| View | Raster pixels | Shared hits | Aligned pixels | Distinct sampled pixels |
|---|---:|---:|---:|---:|
| top | 11333 | 11331 | 10622 | 256 |
| side | 14851 | 14849 | 14241 | 256 |
| three_quarter | 9129 | 9124 | 8569 | 256 |
| logo_closeup | 60976 | 60975 | 60429 | 256 |
| heldout_left | 14423 | 14418 | 13867 | 13867 |
| heldout_right | 7482 | 7478 | 6952 | 6952 |

### Peak PyTorch memory for training and evaluation

| Method | Allocated (GiB) | Reserved (GiB) |
|---|---:|---:|
| Original Mitsuba HKTex | 3.493 | 3.705 |
| Lit HKS | 3.842 | 7.322 |

Mitsuba, Dr.Jit and OptiX allocations are outside the PyTorch memory counters.

### Final full-image metrics using the authors’ metric functions

Computed on the complete held-out 8-bit sRGB images, including background. Mitsuba uses the original tiled renderer and OptiX denoiser. These scores use a different pixel domain and color space from the training curve.

| Method | MSE | PSNR (dB) | SSIM | MS-SSIM | LPIPS ↓ | Final render (s) | PT (KiB) | NPZ (KiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original Mitsuba HKTex | 0.025958 | 15.857 | 0.8437 | 0.7569 | 0.1522 | 2.090 | 1793.7 | 23.3 |
| Lit HKS | 0.026748 | 15.727 | 0.8370 | 0.7576 | 0.1624 | 0.025 | 1793.7 | 23.3 |

Render time covers the two views after renderer and KNN setup. Setup, target rendering, and image-metric time are reported separately in metrics.json.
