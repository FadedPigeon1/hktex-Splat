# Original HKTex versus HKS: full surface-sample training

Original UV surface samples for both; HKS work tiles are not camera pixels. Original optimise loop, configured importance sampling, density controllers and optimizers. Adaptive sampling and density decisions may diverge after learning diverges. No speedup claim is inferred from these experimental full-training records.

**Stage profiling enabled: diagnostic timings include synchronization overhead.**

Surface adapter: `optimized`.

**Explicit shared placement:** all workers use the first original kernel positions/face IDs. Other model fields, RNG, sample pool and held-out batch must match exactly; placement receipts and any rejected local placement proposals are retained.

**Experimental adapter:** raw training/quality measurements only; no validated speedup claim. Full checkpoints and manifests are retained for verification.

| Job | Status |
|---|---|
| native_verify | complete |
| hybrid_verify | complete |
| native_train | complete |
| hybrid_train | complete |

**Boundary-stop experiment:** `avoid_holes=false` differs from the original default boundary policy. The table records the actual setting for each backend.


| Metric | Original HKTex | HKS sample tiles |
|---|---:|---:|
| Completed updates | 1001 | 1001 |
| Final kernel count | 5000 | 5000 |
| Original optimise call seconds (includes setup/verification/plots) | 137.99956573732197 | 191.40632076188922 |
| Training interval seconds (see scope) | 38.854938339442015 | 88.63223319500685 |
| Complete process wall seconds | 170.22079844214022 | 230.24917309731245 |
| Worker body seconds (excludes interpreter entry/initial source scan) | 168.03612479008734 | 227.2164955586195 |
| Last sampled-batch loss | 0.017029136419296265 | 0.017158880829811096 |
| Held-out deployed surface PSNR dB | 22.472201385578323 | 22.476050865785353 |
| Held-out common native-field PSNR dB | 22.472201385578323 | 22.469794334906815 |
| Peak allocated PyTorch bytes | 5050563072 | 2166704640 |
| Peak reserved PyTorch bytes | 5217714176 | 3957325824 |
| Geodesic warning calls | 0 | 0 |
| Geodesic failed-sample events | 0 | 0 |
| Tracer avoid_holes (false = boundary stop) | False | False |

Matched controls and initial model/RNG/pool/held-out receipts: True.
Identical sampled-batch trajectory: False.

## native

Held-out surface quality: `{"native_field": {"mse": 0.005659523420035839, "psnr_db": 22.472201385578323, "exact_match": false}, "trained_backend": {"mse": 0.005659523420035839, "psnr_db": 22.472201385578323, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 5050563072, "reserved_bytes": 5217714176}`.
Density count-change steps (zero-based): `[400, 500, 600, 700, 800]`.

Synchronized inclusive wall times; nested stages overlap. Do not sum rows. First prepare_knn receipt/setup is excluded. Sampling and scheduler calls are not separately timed. Diagnostic overhead is included in whole-run times; use a separate unprofiled run for performance.

| Stage | Calls | Inclusive wall seconds |
|---|---:|---:|
| prepare_knn | 4 | 2.212538681924343 |
| prepare_batch | 4 | 0.042887331917881966 |
| forward_knn | 4 | 0.00526592880487442 |
| compute_loss | 4 | 0.0003984849900007248 |
| density/0/pre_backward_step | 4 | 0.0008099060505628586 |
| density/1/pre_backward_step | 4 | 0.0009476058185100555 |
| backward | 4 | 0.3003665581345558 |
| density/0/post_backward_step | 4 | 0.00023655965924263 |
| density/1/post_backward_step | 4 | 0.11962650902569294 |
| optimizer/0 | 4 | 0.0032295603305101395 |
| optimizer/1 | 4 | 0.0035396572202444077 |
| reset_knn | 4 | 0.00254756398499012 |

Sample/triangle reuse: `[]`.

## hybrid

Held-out surface quality: `{"native_field": {"mse": 0.005662661045789719, "psnr_db": 22.469794334906815, "exact_match": false}, "trained_backend": {"mse": 0.005654509179294109, "psnr_db": 22.476050865785353, "exact_match": false}}`.
Peak PyTorch allocator bytes (excludes some driver/library memory): `{"allocated_bytes": 2166704640, "reserved_bytes": 3957325824}`.
Density count-change steps (zero-based): `[400, 500, 600, 700, 800]`.

Synchronized inclusive wall times; nested stages overlap. Do not sum rows. First prepare_knn receipt/setup is excluded. Sampling and scheduler calls are not separately timed. Diagnostic overhead is included in whole-run times; use a separate unprofiled run for performance.

| Stage | Calls | Inclusive wall seconds |
|---|---:|---:|
| prepare_knn | 4 | 0.0025275088846683502 |
| prepare_batch | 4 | 0.005679171532392502 |
| sample_geometry | 4 | 0.015544470399618149 |
| renderer_preparation | 4 | 0.036191925406455994 |
| spectral::source_state | 4 | 2.7776184771209955 |
| support::triangle_support | 4 | 5.965912910178304 |
| spectral::triangle_coefficients | 4 | 0.023350315168499947 |
| support::kernel_triangle_tile_queue | 4 | 0.006390387192368507 |
| support::splat_forward | 4 | 0.002151336520910263 |
| support::training_contributions | 4 | 0.001154772937297821 |
| forward_knn | 4 | 8.83275587297976 |
| compute_loss | 4 | 0.0006211958825588226 |
| density/0/pre_backward_step | 4 | 0.005005022510886192 |
| density/1/pre_backward_step | 4 | 0.0019093528389930725 |
| backward | 4 | 0.2884680423885584 |
| density/0/post_backward_step | 4 | 0.0002360902726650238 |
| density/1/post_backward_step | 4 | 0.012401454150676727 |
| optimizer/0 | 4 | 0.004292644560337067 |
| optimizer/1 | 4 | 0.004865897819399834 |
| reset_knn | 4 | 0.0026421155780553818 |

Sample/triangle reuse: `[{"step": 400, "samples": 4096, "unique_triangles": 3940, "singleton_triangles": 3790, "samples_per_triangle": 1.0395939086294417}, {"step": 401, "samples": 4096, "unique_triangles": 3910, "singleton_triangles": 3737, "samples_per_triangle": 1.0475703324808183}, {"step": 402, "samples": 4096, "unique_triangles": 3901, "singleton_triangles": 3715, "samples_per_triangle": 1.0499871827736478}, {"step": 403, "samples": 4096, "unique_triangles": 3934, "singleton_triangles": 3783, "samples_per_triangle": 1.0411794611082867}]`.

The original loop and optimizers are inherited. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and final original plots. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
