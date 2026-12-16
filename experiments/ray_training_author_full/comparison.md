# Original Mitsuba HKTex versus lit HKS training

Shared fixed-camera, object-foreground Mitsuba targets without a ground plane. Quality scores use only foreground pixels with verified projection, face and hit position agreement. Native retains its ray integrator and optimizer loop. HKS freshly rasterizes with mitsuba-environment lighting. Training times include synchronization and first-update compilation. Target generation and held-out evaluations are timed separately.

Both arms cycle through the same shuffled foreground pixels and scale the author’s epoch-based learning-rate schedule to the requested number of optimizer updates.

Camera protocol: author-orbit. See camera_sequence.json for the sampled poses.
Common setup and target generation: 181.494 s.
Held-out target: 20 dB (linear RGB clipped to [0, 1]).

| Method | Updates | Training (s) | Evaluation (s) | Final PSNR (dB) | First observed target (s) | Final kernels |
|---|---:|---:|---:|---:|---:|---:|
| Original Mitsuba HKTex | 3840 | 3461.955 | 388.079 | 19.646 | Unreached | 4227 |
| Lit HKS | 3840 | 86.139 | 49.821 | 6.051 | Unreached | 5342 |

Target crossings are observed at evaluation checkpoints. See metrics.json for the trajectory and kernel counts.

### Density changes

| Method | Update | Kernels before | Kernels after |
|---|---:|---:|---:|
| Original Mitsuba HKTex | 1921 | 5000 | 4227 |
| Lit HKS | 308 | 5000 | 5176 |
| Lit HKS | 615 | 5176 | 5756 |
| Lit HKS | 922 | 5756 | 5986 |
| Lit HKS | 1229 | 5986 | 6047 |
| Lit HKS | 1536 | 6047 | 6065 |
| Lit HKS | 1921 | 6065 | 5342 |
### Held-out views

| Method | View | PSNR (dB) | Pixels | Forward (s) |
|---|---|---:|---:|---:|
| Original Mitsuba HKTex | orbit_heldout_00 | 19.102 | 7104 | 8.0859 |
| Original Mitsuba HKTex | orbit_heldout_01 | 20.412 | 11300 | 12.8734 |
| Original Mitsuba HKTex | orbit_heldout_02 | 18.643 | 5564 | 6.3337 |
| Original Mitsuba HKTex | orbit_heldout_03 | 19.261 | 9620 | 10.8143 |
| Original Mitsuba HKTex | orbit_heldout_04 | 20.211 | 12006 | 13.3977 |
| Lit HKS | orbit_heldout_00 | 5.614 | 7104 | 0.0266 |
| Lit HKS | orbit_heldout_01 | 6.557 | 11300 | 0.0311 |
| Lit HKS | orbit_heldout_02 | 5.927 | 5564 | 0.0204 |
| Lit HKS | orbit_heldout_03 | 5.651 | 9620 | 0.0293 |
| Lit HKS | orbit_heldout_04 | 6.274 | 12006 | 0.0319 |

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
| Original Mitsuba HKTex | 13.532 | 13.627 |
| Lit HKS | 4.809 | 5.686 |

Mitsuba, Dr.Jit and OptiX allocations are outside the PyTorch memory counters.

### Verification

HKS support engine (`--hks-support-domain footprint`): `{"approximate": true, "backend": "kernel_footprint", "dynamic_topology_policy": "fresh_kernel_footprint_each_forward", "footprint_radius": 0.15174267998799962, "footprint_tau": 0.01, "influence_bound": "Gaussian attenuation < tau outside each footprint; no KNN rank cutoff", "maximum_face_support": 1344, "retained_pairs": 4135239, "source_count": 5342, "support_engine": "kernel_footprint_triangle_balls", "visible_faces": 6665, "weight_floor": 0.0}`.

Native: original `prb` integrator, max depth 3, 8 gradient samples per ray; held-out predictions traced at 32 spp (HKS output is noise-free).

Loss (both arms): per-ray L1 on clipped RGB after the author log/gamma tone-map (`--loss-space author`). Initial kernels: 5000; 3840 updates.

Target Monte Carlo noise floor: independent render pair PSNR 24.38 dB (per-render variance 0.00182); native held-out MSE includes about one such variance.
