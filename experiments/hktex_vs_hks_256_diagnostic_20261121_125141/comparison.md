# Original HKTex versus HKS: rasterized camera training

Rasterized camera pixels for both; visibility policy fresh; real screen tiles; no importance pool. Inherited original optimisation loop; native density/optimizers stay original. Requested HKS policies are recorded explicitly. Adaptive sampling and density decisions may diverge after learning diverges. No speedup claim is inferred from these experimental full-training records.

HKS fixed sampling-probability cache: `False`; training plots: `False`.

Conservative support pruning requested: `none` (eligible shapes only).

Corner coefficient execution: `parallel`.

Tiled selector merge: `row-topk`.

Surface adapter: `direct`.

**Explicit shared camera initialization:** native initial positions/face IDs and associated residual/mean colors are copied before any update. All other model fields, RNG, evaluation and fixed assets must match. Rejected proposals are retained.

**Custom HKS training experiment:** native uses original policies; HKS uses requested density/optimizer policies. This does not isolate renderer speed.
Requested HKS density: `hks`; optimizer: `original`.

Triangle rasterization backend: `nvdiffrast`; fresh GPU mode retains visibility on device for HKS. Actual camera tiles, image-space texture loss, adaptive density and original-loop optimization. Unlit RGB; held-out quality uses heldout_left.

Visibility: `fresh`; shared target sampling: `gpu`. GPU target times measure host work/enqueue; synchronized whole-run times include completion.

**DIAGNOSTIC / UNVALIDATED:** bounded render variation is allowed. Strict failures and diagnostic acceptance remain recorded. No validated performance or numerical-equivalence claim.

**Experimental adapter:** raw training/quality measurements only; no validated speedup claim. Full checkpoints and manifests are retained for verification.

| Job | Status |
|---|---|
| native_verify | complete |
| hybrid_verify | complete |
| native_train | failed |
| hybrid_train | skipped_after_failure |

Failure in native_train:
```text
  File "/scratch/user/franciscotorres2124/research/hktex/splatting_script/experiments/train_surface.py", line 292, in worker
    trainer.optimise(n_iter=cfg.optim.iters)
  File "/scratch/user/franciscotorres2124/research/hktex/hktex/trainers/base.py", line 204, in optimise
    loss.backward()
  File "/scratch/user/franciscotorres2124/.conda/envs/hktex/lib/python3.11/site-packages/torch/_tensor.py", line 630, in backward
    torch.autograd.backward(
  File "/scratch/user/franciscotorres2124/.conda/envs/hktex/lib/python3.11/site-packages/torch/autograd/__init__.py", line 364, in backward
    _engine_run_backward(
  File "/scratch/user/franciscotorres2124/.conda/envs/hktex/lib/python3.11/site-packages/torch/autograd/graph.py", line 865, in _engine_run_backward
    return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 11.63 GiB. GPU 0 has a total capacity of 39.49 GiB of which 2.77 GiB is free. Including non-PyTorch memory, this process has 36.71 GiB memory in use. Of the allocated memory 22.59 GiB is allocated by PyTorch, and 12.07 GiB is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try setting PYTORCH_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  See documentation for Memory Management  (https://pytorch.org/docs/stable/notes/cuda.html#environment-variables)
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
