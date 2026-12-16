# Original Mitsuba HKTex versus lit HKS training

Shared fixed-camera, object-foreground Mitsuba targets without a ground plane. Quality scores use only foreground pixels with verified projection, face and hit position agreement. Native retains its ray integrator and optimizer loop. HKS freshly rasterizes with mitsuba-environment lighting. Training times include synchronization and first-update compilation. Target generation and held-out evaluations are timed separately.

Both arms cycle through the same shuffled foreground pixels and scale the author’s epoch-based learning-rate schedule to the requested number of optimizer updates.

Common setup and target generation: 67.416 s.
Held-out target: 20 dB (linear RGB clipped to [0, 1]).

| Method | Updates | Training (s) | Evaluation (s) | Final PSNR (dB) | First observed target (s) | Final kernels |
|---|---:|---:|---:|---:|---:|---:|
| Original Mitsuba HKTex | 32 | 22.404 | 53.917 | 7.512 | Unreached | 1000 |
| Lit HKS | 32 | 0.607 | 3.599 | 7.577 | Unreached | 1000 |

Target crossings are observed at evaluation checkpoints. See metrics.json for the trajectory and kernel counts.

### Density changes

| Method | Update | Kernels before | Kernels after |
|---|---:|---:|---:|
### Held-out views

| Method | View | PSNR (dB) | Pixels | Forward (s) |
|---|---|---:|---:|---:|
| Original Mitsuba HKTex | heldout_left | 8.094 | 3317 | 2.6429 |
| Original Mitsuba HKTex | heldout_right | 6.511 | 1603 | 1.4059 |
| Lit HKS | heldout_left | 8.133 | 3317 | 0.0069 |
| Lit HKS | heldout_right | 6.614 | 1603 | 0.0057 |

### Foreground coverage

| View | Raster pixels | Shared hits | Aligned pixels | Distinct sampled pixels |
|---|---:|---:|---:|---:|
| top | 2838 | 2834 | 2495 | 1024 |
| side | 3722 | 3719 | 3422 | 1024 |
| three_quarter | 2288 | 2286 | 1987 | 1024 |
| logo_closeup | 15256 | 15253 | 14965 | 1024 |
| heldout_left | 3605 | 3605 | 3317 | 3317 |
| heldout_right | 1865 | 1861 | 1603 | 1603 |

### Peak PyTorch memory for training and evaluation

| Method | Allocated (GiB) | Reserved (GiB) |
|---|---:|---:|
| Original Mitsuba HKTex | 4.954 | 4.975 |
| Lit HKS | 3.782 | 5.584 |

Mitsuba, Dr.Jit and OptiX allocations are outside the PyTorch memory counters.
