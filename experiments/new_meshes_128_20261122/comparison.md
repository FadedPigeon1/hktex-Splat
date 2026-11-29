# New meshes: frozen-code 128×128 comparison

5,000 initial kernels; 5,000 updates; seed 0; original optimizers/density; shared initialization, camera trajectory, rasterization and GGX lighting. Both implementations use the same supervision. HKS is approximate. No optimization changes during this study. Built-in native/HKS checks precede training. These are matched camera-training comparisons, not the complete published HKTex experiment. Offline spectral preprocessing is shared and excluded from training/worker measurements.

| Mesh | Status | Native / HKS training s | Native / HKS worker s | Native / HKS own-renderer PSNR dB | HKS params in native field dB | Allocated GiB native / HKS | Final kernels native / HKS |
|---|---|---|---|---|---|---|---|
| [teapot](teapot/comparison.md) | Complete (approximate HKS) | 108.730 / 78.193 | 129.905 / 111.341 | 28.744 / 29.534 | 29.061 | 4.267 / 0.713 | 5000 / 5000 |
| [basketball](basketball_buffer2048/comparison.md) | Complete (approximate HKS) | 164.700 / 122.344 | 190.919 / 150.671 | 29.277 / 29.183 | 29.167 | 7.538 / 0.570 | 5000 / 5000 |
| [light_saber_small](light_saber_small/comparison.md) | Incomplete: stopped non-progressing native training | — / — | — / — | — / — | — | — / — | — / — |
| bowl | Unrun: user requested exclusion; no color texture | — / — | — / — | — / — | — | — / — | — / — |
| light_saber | Preprocessing failed (SIGSEGV) | — / — | — / — | — / — | — | — / — | — / — |
| punga_chips | Stopped by user during preprocessing | — / — | — / — | — / — | — | — / — | — / — |
| skull | Stopped by user during preprocessing | — / — | — / — | — / — | — | — / — | — / — |

Only full completed pairs support an update-time ratio. Worker columns show the training worker, including its setup, checks, evaluation and saving; separate preflight workers and parent orchestration are excluded. Batch status JSON retains complete workflow wall time. Quality is foreground-sample-weighted, with per-view values in each result.json. Memory is PyTorch allocated training peak; reserved values and kernel trajectories remain in original artifacts. No ray-tracing performance claim.

Click completed/stopped mesh names for their per-mesh reports. The first basketball attempt is retained in basketball/; the table uses the documented shared-2-GiB retry in basketball_buffer2048/. Other runs use the scratch budgets recorded in their manifests. All input geometry, eigen settings and learning policies are unchanged. Raw assets are unchanged. Bowl was excluded by the user; failed/incomplete rows are not speed results.

**Study stopped at the user’s request.** Only the agent’s two preprocessing steps were cancelled; the allocation and interactive shell remain open. Chips/skull preprocessing must restart because no complete spectral archive was produced. Exact future commands are retained in remaining_plan.json. The light-saber runtime/crash cases require investigation; more allocation time alone is not a verified fix.
