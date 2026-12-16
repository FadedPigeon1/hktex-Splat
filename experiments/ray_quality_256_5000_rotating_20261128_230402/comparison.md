# Original Mitsuba HKTex versus lit HKS training

Shared fixed-camera, object-foreground Mitsuba targets without a ground plane. Quality scores use only foreground pixels with verified projection, face and hit position agreement. Native retains its ray integrator and optimizer loop. HKS freshly rasterizes and uses analytic GGX. Training times include synchronization and first-update compilation. Target generation and held-out evaluations are timed separately.

Both arms cycle through the same shuffled foreground pixels and scale the author’s epoch-based learning-rate schedule to the requested number of optimizer updates.

Common setup and target generation: 73.656 s.
Held-out target: 20 dB (linear RGB clipped to [0, 1]).

| Method | Updates | Training (s) | Evaluation (s) | Final PSNR (dB) | First observed target (s) | Final kernels |
|---|---:|---:|---:|---:|---:|---:|
| Original Mitsuba HKTex | 5000 | 2754.089 | 262.941 | 18.733 | Unreached | 3099 |
| Lit HKS | 5000 | 44.839 | 41.490 | 13.401 | Unreached | 3728 |

Target crossings are observed at evaluation checkpoints. See metrics.json for the trajectory and kernel counts.

### Density changes

| Method | Update | Kernels before | Kernels after |
|---|---:|---:|---:|
| Original Mitsuba HKTex | 308 | 1000 | 1295 |
| Original Mitsuba HKTex | 615 | 1295 | 1813 |
| Original Mitsuba HKTex | 922 | 1813 | 2390 |
| Original Mitsuba HKTex | 1229 | 2390 | 2845 |
| Original Mitsuba HKTex | 1536 | 2845 | 3106 |
| Original Mitsuba HKTex | 1843 | 3106 | 3282 |
| Original Mitsuba HKTex | 1921 | 3282 | 2923 |
| Original Mitsuba HKTex | 2150 | 2923 | 3023 |
| Original Mitsuba HKTex | 2457 | 3023 | 3099 |
| Lit HKS | 401 | 1000 | 1100 |
| Lit HKS | 601 | 1100 | 1188 |
| Lit HKS | 801 | 1188 | 1283 |
| Lit HKS | 1001 | 1283 | 1386 |
| Lit HKS | 1201 | 1386 | 1497 |
| Lit HKS | 1401 | 1497 | 1617 |
| Lit HKS | 1601 | 1617 | 1746 |
| Lit HKS | 1801 | 1746 | 1886 |
| Lit HKS | 2001 | 1886 | 2037 |
| Lit HKS | 2201 | 2037 | 2207 |
| Lit HKS | 2401 | 2207 | 2383 |
| Lit HKS | 2601 | 2383 | 2604 |
| Lit HKS | 2801 | 2604 | 2835 |
| Lit HKS | 3001 | 2835 | 3099 |
| Lit HKS | 3201 | 3099 | 3395 |
| Lit HKS | 3401 | 3395 | 3728 |
### Held-out views

| Method | View | PSNR (dB) | Pixels | Forward (s) |
|---|---|---:|---:|---:|
| Original Mitsuba HKTex | heldout_left | 19.679 | 13867 | 15.7647 |
| Original Mitsuba HKTex | heldout_right | 17.302 | 6952 | 7.8864 |
| Lit HKS | heldout_left | 15.145 | 13867 | 0.0147 |
| Lit HKS | heldout_right | 11.200 | 6952 | 0.0103 |

### Foreground coverage

| View | Raster pixels | Shared hits | Aligned pixels | Distinct sampled pixels |
|---|---:|---:|---:|---:|
| top | 11333 | 11331 | 10622 | 10622 |
| side | 14851 | 14849 | 14241 | 14241 |
| three_quarter | 9129 | 9124 | 8569 | 8569 |
| logo_closeup | 60976 | 60975 | 60429 | 60429 |
| heldout_left | 14423 | 14418 | 13867 | 13867 |
| heldout_right | 7482 | 7478 | 6952 | 6952 |

### Peak PyTorch memory for training and evaluation

| Method | Allocated (GiB) | Reserved (GiB) |
|---|---:|---:|
| Original Mitsuba HKTex | 3.578 | 3.705 |
| Lit HKS | 4.124 | 7.438 |

Mitsuba, Dr.Jit and OptiX allocations are outside the PyTorch memory counters.
