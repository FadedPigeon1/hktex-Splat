# Teapot HKS timeline and optimization check

One A100-PCIE-40GB, 128×128, 5,000 kernels, seed 0, four rotating GGX views, 200 updates, fresh nvdiffrast visibility, shared coefficients, footprint τ=0.01 and weight floor 0. Original optimizer and density settings. No native training comparison in this experiment.

## Unprofiled measurements

The optimized worker ran first, then the original code in a temporary directory verified against the timeline worker's source hashes. The final worker repeated the optimized code. The workers matched initialization, sampler, held-out batch, camera metadata sequence and recorded controls except for seven HKS source files. All performed 200 fresh rasterizations. Compiler caches were shared. Every run includes first-use overhead and stalls in the training interval. The median recorded update skips the first 20 updates and starts after data loading. Forward latency uses held-out geometry with fixed visibility.

| Metric | Before (warmed by trace) | After (first) | After (repeat) |
|---|---:|---:|---:|
| Training interval (s) | 4.6243 | 9.4337 | 4.6457 |
| Median recorded update (ms) | 16.9959 | 14.9750 | 14.2654 |
| First recorded update (ms) | 759.5731 | 2753.0331 | 1361.3954 |
| Slowest recorded update after warmup (ms) | 18.9030 | 3026.7043 | 16.0797 |
| Median forward (ms) | 10.8767 | 9.9367 | 12.7347 |
| Held-out HKS PSNR (dB) | 24.2357 | 24.2283 | 24.2118 |
| Held-out native evaluation of HKS parameters (dB) | 24.0396 | 24.0310 | 24.0168 |
| Peak allocated MiB | 764.3560 | 753.1489 | 753.9214 |
| Peak reserved MiB | 1446.0000 | 1446.0000 | 1446.0000 |
| Final kernels | 5000.0000 | 5000.0000 | 5000.0000 |

## Correctness and limits

All workers passed GPU operator and gradient checks. Strict native field equivalence failed under the existing explicit approximation policy. The optimized all-kernel replay had maximum absolute RGB error 1.04e-7 and one differing top-membership row on 1,024 samples. Extra GPU checks in edges.log included support ordering, empty segments, overflow and tied top-30 weights. No density change occurred in this short window. Long-run quality, density changes, other assets and nonzero weight pruning remain untested here.

## CUDA timeline before optimization

fresh.py captured steps 100–111 using torch.profiler, with markers at prepare_knn. The time from one marker to the next includes the next camera batch. The raw trace is timeline.json. timings.txt covers 102–109 including the 2.217 s outlier at step index 105. clean.txt covers 106–109, one full camera cycle. That cycle averaged 27.61 ms per profiled update, 18.94 ms with GPU kernel or transfer activity and 7.20 ms of CPU stream synchronization, of which 6.74 ms overlapped GPU activity. These are overlapping diagnostics. No unprofiled idle fraction is inferred.

The four largest coefficient kernels together occupied 8.40 ms per profiled update. Heat forward and backward used 2.53 and 3.07 ms. Metric forward and backward used 1.40 ms each. The largest radix sort kernel family used 1.79 ms, emission 1.66 ms and top-30 merge 0.72 ms. The 246k pairs in the validation oracle were a subset. The final training frame had about 1.2M pairs.

## Changes

Face-major FP64 distance blocks produce ordered support without sorting the combined keys. Fixed mesh bounds are precomputed, with fresh source embeddings and visibility every step. Shared vertex keys use int32 only when safe. Sorted kernel IDs supply segment offsets by binary search. The top-30 merge skips exhausted pixels on device. Frame statistics reuse visible counts, and single-material targets avoid a redundant material mask. No original HKTex code or benchmark gates changed.


## Interpretation

Median recorded updates took 11.9–16.1% less time. The repeat improved all four per-view medians. The first optimized run incurred a 3.03 s update at zero-based index 105. The repeat avoided this stall but spent 0.60 s longer than the warmed baseline on its first update. Compilation is plausible but unconfirmed. The 200-update interval was essentially tied on repeat, and forward-only measurements varied in both directions. This does not establish an end-to-end speedup or a win over native HKTex. Next, measure a longer matched run spanning density changes and investigate the shared spectral heat and metric adjoints.
