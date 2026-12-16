# Original HKTex versus HKS: rasterized camera training

Rasterized camera pixels for both; visibility policy fresh; real screen tiles; no importance pool. Inherited original optimisation loop; native density/optimizers stay original. Requested HKS policies are recorded explicitly. Adaptive sampling and density decisions may diverge after learning diverges. No speedup claim is inferred from these experimental full-training records.

HKS fixed sampling-probability cache: `False`; training plots: `False`.

Corner coefficient execution: `shared`.

**Approximation experiment:** strict GPU/eager operator checks remain required. Initial target PSNR may be up to 0.5 dB below native. Final quality and speed are unvalidated until measured.

**Kernel-driven Heat-Kernel Splatting:** each kernel splats to every visible triangle within its spectral footprint (Gaussian attenuation >= tau=0.01); no per-pixel KNN. Approximates the all-kernel HKTex field, not native KNN-50; verified against the all-kernel oracle (RGB tol 0.001).

Association: kernel footprint (spectral radius, tau=0.01).

Surface adapter: `direct`.

**Explicit shared camera initialization:** native initial positions/face IDs and associated residual/mean colors are copied before any update. All other model fields, RNG, evaluation and fixed assets must match. Rejected proposals are retained.

**Precomputed lighting (relighting):** both fields learn linear albedo; each pixel is rendered as albedo times a fixed per-pixel shading multiplier from the lit dataset (training presets: `/scratch/user/franciscotorres2124/research/hktex/experiments/teapot_lit/day, /scratch/user/franciscotorres2124/research/hktex/experiments/teapot_lit/sunset, /scratch/user/franciscotorres2124/research/hktex/experiments/teapot_lit/night`). Held-out presets (`/scratch/user/franciscotorres2124/research/hktex/experiments/teapot_lit/overcast, /scratch/user/franciscotorres2124/research/hktex/experiments/teapot_lit/golden_hour`) and albedo ground truth (`/scratch/user/franciscotorres2124/research/hktex/experiments/teapot_lit/albedo`) are evaluated on the test cameras only. Relit/albedo PSNR: sRGB-encoded primary, linear clipped [0,1] also recorded.

Triangle rasterization backend: `nvdiffrast`; fresh GPU mode retains visibility on device for HKS. Actual camera tiles, adaptive density and original-loop optimization. Lighting: `precomputed`; final quality aggregates recorded held-out views, while initial checks and forward latency use the saved first view.

Visibility: `fresh`; shared target sampling: `gpu`. GPU target times measure host work/enqueue; synchronized whole-run times include completion.

**Experimental adapter:** raw training/quality measurements only; no validated speedup claim. Full checkpoints and manifests are retained for verification.

| Job | Status |
|---|---|
| hybrid_verify | complete |
| hybrid_train | failed |

Validation diagnostics for hybrid_verify (not performance measurements):
GPU/eager implementation checks: `True`; native-field equivalence: `False`.
Approximation accepted: `True`; initial PSNR drop dB: `-0.0010315195228596877`.
Support missing native selected weight fraction: `0.0`.
Native-candidate replay: {"samples": 933, "candidate_ids_equal": true, "native_response_max_abs": 3.552436828613281e-05, "native_rgb_max_abs": 1.0557472705841064e-05, "native_top_ids_equal": true, "operator_rgb_max_abs": 2.8312206268310547e-07, "operator_contributions": {"ordered_ids_equal": true, "membership_equal": true, "weights_by_source_close": true, "padding_valid": true, "rows_with_different_membership": 0, "max_weight_error_same_membership": 6.496906280517578e-06, "passed": true}, "operator_passed": true}.
Replay/native parameter VJPs all close: `True`.

Failure in hybrid_train:
```text
    query_points = eigalbo_interp.query_points(
                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/scratch/user/franciscotorres2124/research/hktex/hktex/modules/eigen_albo_knn.py", line 178, in query_points
    evals, evecs, _ = self.knn_gather.gather_queries(
                      ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/scratch/user/franciscotorres2124/research/hktex/hktex/knn_heat/knn_heat/knn_gather.py", line 189, in gather_queries
    evals_flat = _ops._gather_evals_flat(m_idx, m_w, evals)  # [Q*K, E]
                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/scratch/user/franciscotorres2124/research/hktex/hktex/knn_heat/knn_heat/_ops/gather.py", line 49, in _gather_evals_flat
    return (gathered * m_w.unsqueeze(-1)).sum(dim=1)
            ~~~~~~~~~^~~~~~~~~~~~~~~~~~~
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 532.00 MiB. GPU 0 has a total capacity of 39.49 GiB of which 271.62 MiB is free. Including non-PyTorch memory, this process has 3.68 GiB memory in use. Process 1011090 has 4.34 GiB memory in use. Process 1011085 has 9.03 GiB memory in use. Process 1011087 has 4.34 GiB memory in use. Process 1011086 has 4.34 GiB memory in use. Process 1011088 has 9.03 GiB memory in use. Of the allocated memory 1.47 GiB is allocated by PyTorch, and 167.31 MiB is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try setting PYTORCH_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  See documentation for Memory Management  (https://pytorch.org/docs/stable/notes/cuda.html#environment-variables)
```

Final PSNR uses foreground-sample-weighted MSE across lit test split (training presets). Per-view scores remain in result.json; initial gates and forward latency use the saved first view.

| Metric | Original HKTex | HKS camera pixels |
|---|---:|---:|
| Completed updates | N/A | N/A |
| Final kernel count | N/A | N/A |
| Original optimise call seconds (includes setup/verification/plots) | N/A | N/A |
| Training interval seconds (see scope) | N/A | N/A |
| Forward-only median seconds (fixed input visibility) | N/A | N/A |
| Complete process wall seconds | N/A | N/A |
| Worker body seconds (excludes interpreter entry/initial source scan) | N/A | N/A |
| Last sampled-batch loss | N/A | N/A |
| Held-out deployed camera PSNR dB | N/A | N/A |
| Held-out common native-field PSNR dB | N/A | N/A |
| Peak allocated PyTorch bytes | N/A | N/A |
| Peak reserved PyTorch bytes | N/A | N/A |
| Geodesic warning calls | N/A | N/A |
| Geodesic failed-sample events | N/A | N/A |
| Tracer avoid_holes (false = boundary stop) | N/A | N/A |

The original loop is inherited. Original optimization policies are required; retired custom HKS policies are not supported. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and original plots when enabled. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
