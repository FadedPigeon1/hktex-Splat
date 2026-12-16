# Original HKTex versus HKS: full surface-sample training

Original UV surface samples for both; HKS work tiles are not camera pixels. Original optimise loop, configured importance sampling, density controllers and optimizers. Adaptive sampling and density decisions may diverge after learning diverges. No speedup claim is inferred from these experimental full-training records.

**Experimental adapter:** raw training/quality measurements only; no validated speedup claim. Full checkpoints and manifests are retained for verification.

| Job | Status |
|---|---|
| native_verify | complete |
| hybrid_verify | failed |

Failure in hybrid_verify:
```text
  File "/scratch/user/franciscotorres2124/research/hktex/splatting_script/experiments/train_surface.py", line 217, in worker
    trainer.optimise(n_iter=cfg.optim.iters)
  File "/scratch/user/franciscotorres2124/research/hktex/hktex/trainers/base.py", line 170, in optimise
    kernel_info = self.prepare_knn()
                  ^^^^^^^^^^^^^^^^^^
  File "/scratch/user/franciscotorres2124/research/hktex/hktex_splatting/training/uv_training.py", line 270, in prepare_knn
    self._begin_step()
  File "/scratch/user/franciscotorres2124/research/hktex/hktex_splatting/training/uv_training.py", line 221, in _begin_step
    self._initial_receipt()
  File "/scratch/user/franciscotorres2124/research/hktex/hktex_splatting/training/uv_training.py", line 203, in _initial_receipt
    raise RuntimeError('Initial model/RNG/sample pool/held-out batch mismatch before any update; '
RuntimeError: Initial model/RNG/sample pool/held-out batch mismatch before any update; differing components=['model']; see initial_mismatch.json and initial_actual.pt
```

| Metric | Original HKTex | HKS sample tiles |
|---|---:|---:|
| Completed updates | N/A | N/A |
| Final kernel count | N/A | N/A |
| Original optimise call seconds (includes setup/verification/plots) | N/A | N/A |
| Training interval seconds (see scope) | N/A | N/A |
| Complete process wall seconds | N/A | N/A |
| Worker body seconds (excludes interpreter entry/initial source scan) | N/A | N/A |
| Last sampled-batch loss | N/A | N/A |
| Held-out deployed surface PSNR dB | N/A | N/A |
| Held-out common native-field PSNR dB | N/A | N/A |
| Peak allocated PyTorch bytes | N/A | N/A |
| Peak reserved PyTorch bytes | N/A | N/A |
| Geodesic warning calls | N/A | N/A |
| Geodesic failed-sample events | N/A | N/A |
| Tracer avoid_holes (false = boundary stop) | N/A | N/A |

The original loop and optimizers are inherited. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and final original plots. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
