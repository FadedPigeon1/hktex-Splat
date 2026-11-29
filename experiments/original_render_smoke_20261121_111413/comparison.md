# Original Mitsuba rendering versus HKS rasterization

**Different workloads; no equivalent-rendering speedup claim.** Original: lit principled material, configured path integrator/ground plane/sampling and requested denoising. HKS: unlit object RGB, black background, one center sample per pixel, fresh triangle rasterization each frame.

Both arms load the same checkpoint and use the same recorded object cameras and resolution. No PSNR between these differently shaded images is reported. The known HKS/eager RGB discrepancy at 128 resolution is unresolved; this benchmark does not replace that gate.

| Method | Status | First frame s | Median full frame s | FPS from median | Peak Torch allocated GiB |
|---|---|---:|---:|---:|---:|
| native | complete | 37.113954732980346 | 0.15070987399667501 | 6.635265317931738 | 2.1375346183776855 |
| hybrid | complete | 42.158989167015534 | 0.011956761998590082 | 83.63468304528584 | 1.967818260192871 |

Full frame wall timing includes fresh geometry/scene preparation, rendering and GPU completion. Images are saved outside frame timing. Native follows the original renderer cache flush/reset lifecycle. Warmup frames are excluded from medians; first-frame time is separate. Worker setup/checkpoint loading and full process times remain in receipts. Torch memory excludes Mitsuba/Dr.Jit/OptiX allocations; it is not a complete renderer VRAM comparison. Frames cycle recorded views; these are not per-view medians.
