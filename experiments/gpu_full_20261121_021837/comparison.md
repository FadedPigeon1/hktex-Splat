# Camera training resolution scaling

Fresh triangle rasterization each frame. Compare native and HKS within each resolution. Different resolutions are different workloads. Ratios do not establish equal quality or convergence. Diagnostic render allowances never establish a validated speedup.

| Resolution | Method | Status | Training seconds | Complete training worker seconds | Held-out PSNR | Final kernels | Peak allocated GiB |
|---|---|---|---:|---:|---:|---:|---:|
| 64 | native | skipped_after_failure | — | — | — | — | — |
| 64 | hybrid | skipped_after_failure | — | — | — | — | — |
| 128 | native | preview | — | — | — | — | — |
| 128 | hybrid | preview | — | — | — | — | — |
| 256 | native | preview | — | — | — | — | — |
| 256 | hybrid | preview | — | — | — | — | — |

Detailed paired receipts and quality/verification evidence are retained in each resolution directory.
