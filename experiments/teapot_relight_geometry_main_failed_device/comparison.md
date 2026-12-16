# Original HKTex versus HKS: rasterized camera training

Rasterized camera pixels for both; visibility policy fresh; real screen tiles; no importance pool. Inherited original optimisation loop; native density/optimizers stay original. Requested HKS policies are recorded explicitly. Adaptive sampling and density decisions may diverge after learning diverges. No speedup claim is inferred from these experimental full-training records.

HKS fixed sampling-probability cache: `False`; training plots: `False`.

Corner coefficient execution: `shared`.

**Approximation experiment:** strict GPU/eager operator checks remain required. Initial target PSNR may be up to 0.5 dB below native. Final quality and speed are unvalidated until measured.

**Kernel-driven Heat-Kernel Splatting:** each kernel splats to every visible triangle within its spectral footprint (Gaussian attenuation >= tau=0.01); no per-pixel KNN. Approximates the all-kernel HKTex field, not native KNN-50; verified against the all-kernel oracle (RGB tol 0.001).

Association: kernel footprint (spectral radius, tau=0.01).

Surface adapter: `direct`.

**Explicit shared camera initialization:** native initial positions/face IDs and associated residual/mean colors are copied before any update. All other model fields, RNG, evaluation and fixed assets must match. Rejected proposals are retained.

**Precomputed lighting (relighting):** both fields learn linear albedo; each pixel is rendered as albedo times a fixed per-pixel shading multiplier from the lit dataset (training presets: `/scratch/user/franciscotorres2124/research/hktex/experiments/teapot_lit/day, /scratch/user/franciscotorres2124/research/hktex/experiments/teapot_lit/sunset, /scratch/user/franciscotorres2124/research/hktex/experiments/teapot_lit/night`). Held-out presets (`/scratch/user/franciscotorres2124/research/hktex/experiments/teapot_lit/overcast, /scratch/user/franciscotorres2124/research/hktex/experiments/teapot_lit/golden_hour`) and albedo ground truth (`None`) are evaluated on the test cameras only. Relit/albedo PSNR: sRGB-encoded primary, linear clipped [0,1] also recorded.

Kernel budget: `author` (main experiment: upstream densification cap, 5x the initial kernels; kernel counts may differ between arms).

Triangle rasterization backend: `nvdiffrast`; fresh GPU mode retains visibility on device for HKS. Actual camera tiles, adaptive density and original-loop optimization. Lighting: `precomputed`; final quality aggregates recorded held-out views, while initial checks and forward latency use the saved first view.

Visibility: `fresh`; shared target sampling: `gpu`. GPU target times measure host work/enqueue; synchronized whole-run times include completion.

**Experimental adapter:** raw training/quality measurements only; no validated speedup claim. Full checkpoints and manifests are retained for verification.

| Job | Status |
|---|---|
| native_verify | failed |
| hybrid_verify | skipped_after_failure |
| native_train | skipped_after_failure |
| hybrid_train | skipped_after_failure |

Failure in native_verify:
```text
    return self._call_impl(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/scratch/user/franciscotorres2124/.conda/envs/hktex/lib/python3.11/site-packages/torch/nn/modules/module.py", line 1787, in _call_impl
    return forward_call(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/scratch/user/franciscotorres2124/research/hktex/hktex_splatting/training/learned_lighting.py", line 148, in forward
    basis = torch.cat([basis[:, :9], self.light_columns(*surface, preset_index).to(basis)], 1)
                                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/scratch/user/franciscotorres2124/research/hktex/hktex_splatting/training/learned_lighting.py", line 106, in light_columns
    offset = self.light_position[p] - position[:, None, :]
             ~~~~~~~~~~~~~~~~~~~~~~~^~~~~~~~~~~~~~~~~~~~~~
RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!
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
