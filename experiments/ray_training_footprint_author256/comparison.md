# Original Mitsuba HKTex versus lit HKS training

Shared fixed-camera, object-foreground Mitsuba targets without a ground plane. Quality scores use only foreground pixels with verified projection, face and hit position agreement. Native retains its ray integrator and optimizer loop. HKS freshly rasterizes with mitsuba-environment lighting. Training times include synchronization and first-update compilation. Target generation and held-out evaluations are timed separately.

Both arms cycle through the same shuffled foreground pixels and scale the author’s epoch-based learning-rate schedule to the requested number of optimizer updates.

Camera protocol: author-orbit. See camera_sequence.json for the sampled poses.
Common setup and target generation: 165.252 s.
Held-out target: 20 dB (linear RGB clipped to [0, 1]).

| Method | Updates | Training (s) | Evaluation (s) | Final PSNR (dB) | First observed target (s) | Final kernels |
|---|---:|---:|---:|---:|---:|---:|
| Original Mitsuba HKTex | 500 | 404.457 | 248.866 | 17.766 | Unreached | 1400 |
| Lit HKS | 500 | 6.829 | 5.090 | 18.320 | Unreached | 1400 |

Target crossings are observed at evaluation checkpoints. See metrics.json for the trajectory and kernel counts.

### Density changes

| Method | Update | Kernels before | Kernels after |
|---|---:|---:|---:|
| Original Mitsuba HKTex | 308 | 1000 | 1400 |
| Lit HKS | 308 | 1000 | 1400 |
### Held-out views

| Method | View | PSNR (dB) | Pixels | Forward (s) |
|---|---|---:|---:|---:|
| Original Mitsuba HKTex | orbit_heldout_00 | 17.161 | 7104 | 7.8679 |
| Original Mitsuba HKTex | orbit_heldout_01 | 18.591 | 11300 | 12.7368 |
| Original Mitsuba HKTex | orbit_heldout_02 | 16.913 | 5564 | 6.1408 |
| Original Mitsuba HKTex | orbit_heldout_03 | 17.382 | 9620 | 10.5730 |
| Original Mitsuba HKTex | orbit_heldout_04 | 18.223 | 12006 | 13.0407 |
| Lit HKS | orbit_heldout_00 | 17.765 | 7104 | 0.0106 |
| Lit HKS | orbit_heldout_01 | 19.033 | 11300 | 0.0104 |
| Lit HKS | orbit_heldout_02 | 17.503 | 5564 | 0.0092 |
| Lit HKS | orbit_heldout_03 | 17.984 | 9620 | 0.0111 |
| Lit HKS | orbit_heldout_04 | 18.771 | 12006 | 0.0109 |

### Foreground coverage

| View | Raster pixels | Shared hits | Aligned pixels | Distinct sampled pixels |
|---|---:|---:|---:|---:|
| orbit_train_00 | 6096 | 6094 | 5616 | 5616 |
| orbit_train_01 | 7654 | 7651 | 7151 | 7151 |
| orbit_train_02 | 8285 | 8284 | 7875 | 7875 |
| orbit_train_03 | 8107 | 8106 | 7700 | 7700 |
| orbit_train_04 | 6789 | 6785 | 6296 | 6296 |
| orbit_train_05 | 11069 | 11066 | 10522 | 10522 |
| orbit_train_06 | 11651 | 11648 | 11195 | 11195 |
| orbit_train_07 | 9832 | 9825 | 9244 | 9244 |
| orbit_train_08 | 11859 | 11854 | 11328 | 11328 |
| orbit_train_09 | 10647 | 10644 | 10103 | 10103 |
| orbit_train_10 | 12177 | 12173 | 11621 | 11621 |
| orbit_train_11 | 12126 | 12119 | 11589 | 11589 |
| orbit_train_12 | 7258 | 7254 | 6887 | 6887 |
| orbit_train_13 | 11487 | 11484 | 11004 | 11004 |
| orbit_train_14 | 9331 | 9330 | 8953 | 8953 |
| orbit_train_15 | 11590 | 11587 | 11004 | 11004 |
| orbit_heldout_00 | 7638 | 7632 | 7104 | 7104 |
| orbit_heldout_01 | 11870 | 11866 | 11300 | 11300 |
| orbit_heldout_02 | 6038 | 6031 | 5564 | 5564 |
| orbit_heldout_03 | 10160 | 10158 | 9620 | 9620 |
| orbit_heldout_04 | 12515 | 12508 | 12006 | 12006 |

### Peak PyTorch memory for training and evaluation

| Method | Allocated (GiB) | Reserved (GiB) |
|---|---:|---:|
| Original Mitsuba HKTex | 13.371 | 13.527 |
| Lit HKS | 4.332 | 5.637 |

Mitsuba, Dr.Jit and OptiX allocations are outside the PyTorch memory counters.

### Verification

HKS support engine (`--hks-support-domain footprint`): `{"approximate": true, "backend": "kernel_footprint", "dynamic_topology_policy": "fresh_kernel_footprint_each_forward", "footprint_radius": 0.15174267998799962, "footprint_tau": 0.01, "influence_bound": "Gaussian attenuation < tau outside each footprint; no KNN rank cutoff", "maximum_face_support": 293, "retained_pairs": 1149971, "source_count": 1400, "support_engine": "kernel_footprint_triangle_balls", "visible_faces": 6665, "weight_floor": 0.0}`.

Native: original `prb` integrator, max depth 3, 8 gradient samples per ray; held-out predictions traced at 32 spp (HKS output is noise-free).

Target Monte Carlo noise floor: independent render pair PSNR 24.38 dB (per-render variance 0.00182); native held-out MSE includes about one such variance.
