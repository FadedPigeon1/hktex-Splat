# Original Mitsuba HKTex versus lit HKS training

Shared fixed-camera, object-foreground Mitsuba targets without a ground plane. Quality scores use only foreground pixels with verified projection, face and hit position agreement. Native retains its ray integrator and optimizer loop. HKS freshly rasterizes and uses analytic GGX. Training times include synchronization and first-update compilation. Target generation and held-out evaluations are timed separately.

Common setup and target generation: 13.950 s.
Held-out target: 20 dB (linear RGB clipped to [0, 1]).

| Method | Updates | Training (s) | Evaluation (s) | Final PSNR (dB) | First observed target (s) | Final kernels |
|---|---:|---:|---:|---:|---:|---:|
| Original Mitsuba HKTex | 405 | 192.597 | 41.551 | 8.130 | Unreached | 1299 |
| Lit HKS | 405 | 3.873 | 0.687 | 6.339 | Unreached | 1100 |

Target crossings are observed at evaluation checkpoints. See metrics.json for the trajectory and kernel counts.

### Density changes

| Method | Update | Kernels before | Kernels after |
|---|---:|---:|---:|
| Original Mitsuba HKTex | 308 | 1000 | 1299 |
| Lit HKS | 401 | 1000 | 1100 |
### Held-out views

| Method | View | PSNR (dB) | Pixels | Forward (s) |
|---|---|---:|---:|---:|
| Original Mitsuba HKTex | heldout_left | 8.667 | 3317 | 3.1529 |
| Original Mitsuba HKTex | heldout_right | 7.194 | 1603 | 1.6553 |
| Lit HKS | heldout_left | 6.998 | 3317 | 0.0064 |
| Lit HKS | heldout_right | 5.229 | 1603 | 0.0053 |

### Foreground coverage

| View | Raster pixels | Shared hits | Aligned pixels | Used |
|---|---:|---:|---:|---:|
| top | 2838 | 2834 | 2495 | 128 |
| side | 3722 | 3719 | 3422 | 128 |
| three_quarter | 2288 | 2286 | 1987 | 128 |
| logo_closeup | 15256 | 15253 | 14965 | 128 |
| heldout_left | 3605 | 3605 | 3317 | 3317 |
| heldout_right | 1865 | 1861 | 1603 | 1603 |

### Peak PyTorch memory for training and evaluation

| Method | Allocated (GiB) | Reserved (GiB) |
|---|---:|---:|
| Original Mitsuba HKTex | 3.485 | 3.686 |
| Lit HKS | 3.819 | 7.332 |

Mitsuba, Dr.Jit and OptiX allocations are outside the PyTorch memory counters.
