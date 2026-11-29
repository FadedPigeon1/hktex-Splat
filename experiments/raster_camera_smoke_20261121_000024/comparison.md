# Original HKTex versus HKS: rasterized camera training

Rasterized camera pixels for both; fresh triangles/visibility each frame; real screen tiles; no importance pool. Inherited original optimisation loop; native density/optimizers stay original. Requested HKS policies are recorded explicitly. Adaptive sampling and density decisions may diverge after learning diverges. No speedup claim is inferred from these experimental full-training records.

HKS fixed sampling-probability cache: `False`; training plots: `False`.

Tiled selector merge: `row-radix`.

Surface adapter: `direct`.

**Explicit shared placement:** all workers use the first original kernel positions/face IDs. Other model fields, RNG, sample pool and held-out batch must match exactly; placement receipts and any rejected local placement proposals are retained.

Fresh CPU triangle rasterization per frame, actual camera pixel tiles, image-space texture loss, adaptive density and original-loop optimization. No surface importance pool. Unlit RGB; no material shading. Held-out quality uses heldout_left.

**Experimental adapter:** raw training/quality measurements only; no validated speedup claim. Full checkpoints and manifests are retained for verification.

| Job | Status |
|---|---|
| native_verify | complete |
| hybrid_verify | failed |
| native_train | skipped_after_failure |
| hybrid_train | skipped_after_failure |

Failure in hybrid_verify:
```text
    trainer.optimise(n_iter=cfg.optim.iters)
  File "/scratch/user/franciscotorres2124/research/hktex/hktex/trainers/base.py", line 170, in optimise
    kernel_info = self.prepare_knn()
                  ^^^^^^^^^^^^^^^^^^
  File "/scratch/user/franciscotorres2124/research/hktex/hktex_splatting/training/uv_training.py", line 365, in prepare_knn
    self._begin_step()
  File "/scratch/user/franciscotorres2124/research/hktex/hktex_splatting/training/uv_training.py", line 304, in _begin_step
    self._initial_receipt()
  File "/scratch/user/franciscotorres2124/research/hktex/hktex_splatting/training/uv_training.py", line 295, in _initial_receipt
    if not gate['passed']: raise RuntimeError('Surface-sample RGB/gradient validation failed; see sample_validation.json')
                           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
RuntimeError: Surface-sample RGB/gradient validation failed; see sample_validation.json
```

| Metric | Original HKTex | HKS camera pixels |
|---|---:|---:|
| Completed updates | N/A | N/A |
| Final kernel count | N/A | N/A |
| Original optimise call seconds (includes setup/verification/plots) | N/A | N/A |
| Training interval seconds (see scope) | N/A | N/A |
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

The original loop is inherited. Original optimization policies are the default; custom HKS policies are explicitly labeled when selected. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and original plots when enabled. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
