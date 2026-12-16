# Original Mitsuba HKTex versus lit HKS training

Shared fixed-camera, object-foreground Mitsuba targets without a ground plane. Quality scores use only foreground pixels with verified projection, face and hit position agreement. Native retains its ray integrator and optimizer loop. HKS freshly rasterizes and uses analytic GGX. Training times include synchronization and first-update compilation. Target generation and held-out evaluations are timed separately.

Common setup and target generation: 12.278 s.
Held-out target: 20 dB (linear RGB clipped to [0, 1]).

| Method | Updates | Training (s) | Evaluation (s) | Final PSNR (dB) | First observed target (s) | Final kernels |
|---|---:|---:|---:|---:|---:|---:|
| Original Mitsuba HKTex | 8 | 13.224 | 56.235 | 7.082 | Unreached | 1000 |
| Lit HKS | 8 | 0.326 | 3.963 | 5.817 | Unreached | 1000 |

Target crossings are observed at evaluation checkpoints. See metrics.json for the trajectory and kernel counts.

### Held-out views

| Method | View | PSNR (dB) | Pixels | Forward (s) |
|---|---|---:|---:|---:|
| Original Mitsuba HKTex | heldout_left | 7.505 | 751 | 0.6972 |
| Original Mitsuba HKTex | heldout_right | 6.229 | 321 | 0.4513 |
| Lit HKS | heldout_left | 6.355 | 751 | 0.0051 |
| Lit HKS | heldout_right | 4.770 | 321 | 0.0047 |

### Foreground coverage

| View | Raster pixels | Shared hits | Aligned pixels | Used |
|---|---:|---:|---:|---:|
| top | 710 | 709 | 530 | 128 |
| side | 933 | 931 | 773 | 128 |
| three_quarter | 570 | 568 | 417 | 128 |
| logo_closeup | 3819 | 3819 | 3678 | 128 |
| heldout_left | 907 | 905 | 751 | 751 |
| heldout_right | 469 | 468 | 321 | 321 |

### Peak PyTorch memory for training and evaluation

| Method | Allocated (GiB) | Reserved (GiB) |
|---|---:|---:|
| Original Mitsuba HKTex | 3.470 | 3.688 |
| Lit HKS | 3.752 | 7.299 |

Mitsuba, Dr.Jit and OptiX allocations are outside the PyTorch memory counters.

This is a diagnostic profile. Synchronized stage timings overlap and add overhead. Use the unprofiled run for speed claims.

### Native stages

| Stage | Calls | Inclusive ms/call |
|---|---:|---:|
| `mitsuba_forward` | 2 | 224.423 |
| `native_density_contributions` | 2 | 4.523 |
| `density/ImportancePruningController/pre_backward_step` | 2 | 0.063 |
| `density/ErrorDensificationController/pre_backward_step` | 2 | 0.045 |
| `mitsuba_backward` | 2 | 326.201 |
| `density/ImportancePruningController/post_backward_step` | 2 | 0.074 |
| `density/ErrorDensificationController/post_backward_step` | 2 | 0.034 |
| `optimizer/0` | 2 | 1.175 |
| `optimizer/1` | 2 | 0.777 |

### HKS stages

| Stage | Calls | Inclusive ms/call |
|---|---:|---:|
| `camera_raster` | 2 | 0.695 |
| `sample_geometry` | 2 | 0.754 |
| `renderer_preparation` | 2 | 0.189 |
| `spectral::source_state` | 2 | 0.828 |
| `selector::spectral_pixel_candidates` | 2 | 0.391 |
| `selector::spectral_triangle_union` | 2 | 0.654 |
| `support::triangle_support` | 2 | 1.145 |
| `spectral::triangle_coefficients` | 2 | 0.307 |
| `support::spectral_pixel_tile_setup` | 2 | 0.274 |
| `support::splat_forward` | 2 | 0.318 |
| `support::training_contributions` | 2 | 0.162 |
| `material_lighting` | 2 | 0.124 |
| `hks_density/observe` | 2 | 0.073 |
| `hks_density/pre_backward_step` | 2 | 1.495 |
| `backward::triangle_coefficients` | 2 | 0.121 |
| `backward::spectral_source` | 2 | 0.088 |
| `hks_backward` | 2 | 1.631 |
| `hks_density/post_backward_step` | 2 | 0.019 |
| `optimizer/0` | 2 | 0.864 |
| `optimizer/1` | 2 | 0.581 |