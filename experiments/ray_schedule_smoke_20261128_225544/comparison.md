# Original Mitsuba HKTex versus lit HKS training

Shared fixed-camera, object-foreground Mitsuba targets without a ground plane. Quality scores use only foreground pixels with verified projection, face and hit position agreement. Native retains its ray integrator and optimizer loop. HKS freshly rasterizes and uses analytic GGX. Training times include synchronization and first-update compilation. Target generation and held-out evaluations are timed separately.

Both arms cycle through the same shuffled foreground pixels and scale the author’s epoch-based learning-rate schedule to the requested number of optimizer updates.

Common setup and target generation: 62.776 s.
Held-out target: 20 dB (linear RGB clipped to [0, 1]).

| Method | Updates | Training (s) | Evaluation (s) | Final PSNR (dB) | First observed target (s) | Final kernels |
|---|---:|---:|---:|---:|---:|---:|
| Original Mitsuba HKTex | 8 | 9.377 | 48.043 | 7.013 | Unreached | 1000 |
| Lit HKS | 8 | 0.229 | 4.014 | 5.738 | Unreached | 1000 |

Target crossings are observed at evaluation checkpoints. See metrics.json for the trajectory and kernel counts.

### Density changes

| Method | Update | Kernels before | Kernels after |
|---|---:|---:|---:|
### Held-out views

| Method | View | PSNR (dB) | Pixels | Forward (s) |
|---|---|---:|---:|---:|
| Original Mitsuba HKTex | heldout_left | 7.505 | 751 | 0.5885 |
| Original Mitsuba HKTex | heldout_right | 6.042 | 321 | 0.3793 |
| Lit HKS | heldout_left | 6.285 | 751 | 0.0049 |
| Lit HKS | heldout_right | 4.675 | 321 | 0.0045 |

### Foreground coverage

| View | Raster pixels | Shared hits | Aligned pixels | Distinct sampled pixels |
|---|---:|---:|---:|---:|
| top | 710 | 709 | 530 | 256 |
| side | 933 | 931 | 773 | 256 |
| three_quarter | 570 | 568 | 417 | 256 |
| logo_closeup | 3819 | 3819 | 3678 | 256 |
| heldout_left | 907 | 905 | 751 | 751 |
| heldout_right | 469 | 468 | 321 | 321 |

### Peak PyTorch memory for training and evaluation

| Method | Allocated (GiB) | Reserved (GiB) |
|---|---:|---:|
| Original Mitsuba HKTex | 3.456 | 3.686 |
| Lit HKS | 3.753 | 7.301 |

Mitsuba, Dr.Jit and OptiX allocations are outside the PyTorch memory counters.
