# Camera training resolution scaling

Fresh triangle rasterization each frame. Compare native and HKS within each resolution. Different resolutions are different workloads. Ratios do not establish equal quality or convergence. Diagnostic render allowances never establish a validated speedup.

| Resolution | Method | Status | Training seconds | Complete training worker seconds | Held-out PSNR | Final kernels | Peak allocated GiB |
|---|---|---|---:|---:|---:|---:|---:|
| 64 | native | COMPLETE | 79.3677689768374 | 157.1360058784485 | 19.82116669544248 | 5000 | 4.7136 |
| 64 | hybrid | COMPLETE | 124.89591225609183 | 231.4687161296606 | 19.746606466043357 | 5000 | 2.3563 |
| 128 | native | skipped_after_failure | — | — | — | — | — |
| 128 | hybrid | skipped_after_failure | — | — | — | — | — |
| 256 | native | preview | — | — | — | — | — |
| 256 | hybrid | preview | — | — | — | — | — |

Detailed paired receipts and quality/verification evidence are retained in each resolution directory.
