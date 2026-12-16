# Original HKTex versus HKS: rasterized camera training

Rasterized camera pixels for both; visibility policy fresh; real screen tiles; no importance pool. Inherited original optimisation loop; native density/optimizers stay original. Requested HKS policies are recorded explicitly. Adaptive sampling and density decisions may diverge after learning diverges. No speedup claim is inferred from these experimental full-training records.

HKS fixed sampling-probability cache: `False`; training plots: `False`.

Conservative support pruning requested: `none` (eligible shapes only).

Corner coefficient execution: `serial`.

Persistent candidate index: `none`; live coefficients are recomputed.

**Approximate kernel-centric HKS:** source-seeded edge-hop support, 4 hops; strict native-field validation required.

Association: kernel-seeded mesh-edge graph; legacy selector-merge setting is inactive.

Surface adapter: `direct`.

**Explicit shared camera initialization:** native initial positions/face IDs and associated residual/mean colors are copied before any update. All other model fields, RNG, evaluation and fixed assets must match. Rejected proposals are retained.

Triangle rasterization backend: `nvdiffrast`; fresh GPU mode retains visibility on device for HKS. Actual camera tiles, image-space texture loss, adaptive density and original-loop optimization. Unlit RGB; held-out quality uses heldout_left.

Visibility: `fresh`; shared target sampling: `gpu`. GPU target times measure host work/enqueue; synchronized whole-run times include completion.

**Experimental adapter:** raw training/quality measurements only; no validated speedup claim. Full checkpoints and manifests are retained for verification.

| Job | Status |
|---|---|
| native_verify | complete |
| hybrid_verify | failed |

Validation diagnostics for hybrid_verify (not performance measurements):
GPU/eager implementation checks: `True`; native-field equivalence: `False`.
Graph support missing native selected weight fraction: `0.8708711266517639`.
Native-candidate replay: {"samples": 907, "candidate_ids_equal": true, "native_response_max_abs": 2.014636993408203e-05, "native_rgb_max_abs": 0.01202613115310669, "native_top_ids_equal": false, "operator_passed": false}.
Replay/native parameter VJPs all close: `False`.

Failure in hybrid_verify:
```text
  File "/scratch/user/franciscotorres2124/research/hktex/splatting_script/experiments/train_surface.py", line 292, in worker
    trainer.optimise(n_iter=cfg.optim.iters)
  File "/scratch/user/franciscotorres2124/research/hktex/hktex/trainers/base.py", line 170, in optimise
    kernel_info = self.prepare_knn()
                  ^^^^^^^^^^^^^^^^^^
  File "/scratch/user/franciscotorres2124/research/hktex/hktex_splatting/training/uv_training.py", line 189, in prepare_knn
    self._begin_step()
  File "/scratch/user/franciscotorres2124/research/hktex/hktex_splatting/training/uv_training.py", line 128, in _begin_step
    self._initial_receipt()
  File "/scratch/user/franciscotorres2124/research/hktex/hktex_splatting/training/uv_training.py", line 118, in _initial_receipt
    raise RuntimeError('Validation failed: '+', '.join(gate.get('failed_checks', ['RGB/gradient consistency']))+
RuntimeError: Validation failed: native_field_equivalence, replay_operator_consistency; see sample_validation.json (native_candidate_replay), kernel_support_failure.pt or render_gate_failure.pt
```

| Metric | Original HKTex | Kernel-centric HKS camera pixels |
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

The original loop is inherited. Original optimization policies are the default; custom HKS policies are explicitly labeled when selected. Adaptive importance errors, sampled batches, kernel counts and density decisions can diverge between methods. Training interval starts after initial receipts/gates and the first batch fetch; includes subsequent sampling, logging and original plots when enabled. No lit Mitsuba image rendering is timed. Checkpoints are verification archives, not an implemented resume API.

Geodesic warnings count repeated failed-sample events across whole worker logs, not unique kernels. The original fallback retains failed positions while other updates continue. COMPLETE and finite final parameters do not imply every geodesic movement succeeded. Diagnostic trace-capture timings are not performance evidence.

Sources unchanged during workflow: True.
