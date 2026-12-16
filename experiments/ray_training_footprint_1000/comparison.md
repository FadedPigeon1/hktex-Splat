# Original Mitsuba HKTex versus lit HKS training

Shared fixed-camera, object-foreground Mitsuba targets without a ground plane. Quality scores use only foreground pixels with verified projection, face and hit position agreement. Native retains its ray integrator and optimizer loop. HKS freshly rasterizes with mitsuba-environment lighting. Training times include synchronization and first-update compilation. Target generation and held-out evaluations are timed separately.

Both arms cycle through the same shuffled foreground pixels and scale the author’s epoch-based learning-rate schedule to the requested number of optimizer updates.

Camera protocol: author-orbit. See camera_sequence.json for the sampled poses.
Common setup and target generation: 46.668 s.
Held-out target: 20 dB (linear RGB clipped to [0, 1]).

| Method | Updates | Training (s) | Evaluation (s) | Final PSNR (dB) | First observed target (s) | Final kernels |
|---|---:|---:|---:|---:|---:|---:|
| Original Mitsuba HKTex | 1000 | 847.376 | 96.631 | 16.459 | Unreached | 2132 |
| Lit HKS | 1000 | 30.919 | 29.282 | 16.757 | Unreached | 1887 |

Target crossings are observed at evaluation checkpoints. See metrics.json for the trajectory and kernel counts.

### Density changes

| Method | Update | Kernels before | Kernels after |
|---|---:|---:|---:|
| Original Mitsuba HKTex | 308 | 1000 | 1322 |
| Original Mitsuba HKTex | 615 | 1322 | 1850 |
| Original Mitsuba HKTex | 922 | 1850 | 2132 |
| Lit HKS | 308 | 1000 | 1264 |
| Lit HKS | 615 | 1264 | 1727 |
| Lit HKS | 922 | 1727 | 1887 |
### Held-out views

| Method | View | PSNR (dB) | Pixels | Forward (s) |
|---|---|---:|---:|---:|
| Original Mitsuba HKTex | orbit_heldout_00 | 15.716 | 344 | 0.8273 |
| Original Mitsuba HKTex | orbit_heldout_01 | 17.677 | 609 | 1.2852 |
| Original Mitsuba HKTex | orbit_heldout_02 | 15.444 | 260 | 0.6745 |
| Original Mitsuba HKTex | orbit_heldout_03 | 15.912 | 499 | 0.6509 |
| Original Mitsuba HKTex | orbit_heldout_04 | 16.806 | 657 | 0.8825 |
| Lit HKS | orbit_heldout_00 | 15.609 | 344 | 0.0054 |
| Lit HKS | orbit_heldout_01 | 18.215 | 609 | 0.0053 |
| Lit HKS | orbit_heldout_02 | 15.313 | 260 | 0.0052 |
| Lit HKS | orbit_heldout_03 | 16.125 | 499 | 0.0056 |
| Lit HKS | orbit_heldout_04 | 17.560 | 657 | 0.0056 |

### Foreground coverage

| View | Raster pixels | Shared hits | Aligned pixels | Distinct sampled pixels |
|---|---:|---:|---:|---:|
| orbit_train_00 | 382 | 382 | 271 | 271 |
| orbit_train_01 | 478 | 477 | 328 | 328 |
| orbit_train_02 | 517 | 517 | 410 | 410 |
| orbit_train_03 | 510 | 509 | 405 | 405 |
| orbit_train_04 | 431 | 430 | 300 | 300 |
| orbit_train_05 | 693 | 691 | 549 | 549 |
| orbit_train_06 | 735 | 735 | 629 | 629 |
| orbit_train_07 | 617 | 616 | 485 | 485 |
| orbit_train_08 | 751 | 747 | 623 | 623 |
| orbit_train_09 | 668 | 665 | 544 | 544 |
| orbit_train_10 | 754 | 753 | 619 | 619 |
| orbit_train_11 | 754 | 752 | 626 | 626 |
| orbit_train_12 | 455 | 453 | 361 | 361 |
| orbit_train_13 | 724 | 722 | 598 | 598 |
| orbit_train_14 | 588 | 586 | 474 | 474 |
| orbit_train_15 | 725 | 722 | 587 | 587 |
| orbit_heldout_00 | 476 | 475 | 344 | 344 |
| orbit_heldout_01 | 746 | 746 | 609 | 609 |
| orbit_heldout_02 | 378 | 378 | 260 | 260 |
| orbit_heldout_03 | 639 | 636 | 499 | 499 |
| orbit_heldout_04 | 791 | 789 | 657 | 657 |

### Peak PyTorch memory for training and evaluation

| Method | Allocated (GiB) | Reserved (GiB) |
|---|---:|---:|
| Original Mitsuba HKTex | 3.496 | 3.684 |
| Lit HKS | 3.972 | 5.621 |

Mitsuba, Dr.Jit and OptiX allocations are outside the PyTorch memory counters.
