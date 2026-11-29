# Original Mitsuba rendering versus HKS rasterization

**Different workloads; no equivalent-rendering speedup claim.** Original: lit principled material, configured path integrator/ground plane/sampling and requested denoising. HKS: unlit object RGB, black background, one center sample per pixel, fresh triangle rasterization each frame.

Both arms load the same checkpoint and use the same recorded object cameras and resolution. No PSNR between these differently shaded images is reported. The known HKS/eager RGB discrepancy at 128 resolution is unresolved; this benchmark does not replace that gate.

| Method | Status | First frame s | Median full frame s | FPS from median | Peak Torch allocated GiB |
|---|---|---:|---:|---:|---:|
| native | failed | — | — | — | — |

Failure: `/scratch/user/franciscotorres2124/research/hktex/experiments/original_render_smoke_20261121_110757/native/failure.json`
```text
Traceback (most recent call last):
  File "/scratch/user/franciscotorres2124/research/hktex/hktex/knn_heat/knn_heat/faiss_knn.py", line 42, in __init__
    import faiss  # type: ignore
    ^^^^^^^^^^^^
  File "/scratch/user/franciscotorres2124/.conda/envs/hktex/lib/python3.11/site-packages/faiss/__init__.py", line 17, in <module>
    from .loader import *
  File "/scratch/user/franciscotorres2124/.conda/envs/hktex/lib/python3.11/site-packages/faiss/loader.py", line 157, in <module>
    from .swigfaiss import *
  File "/scratch/user/franciscotorres2124/.conda/envs/hktex/lib/python3.11/site-packages/faiss/swigfaiss.py", line 13, in <module>
    from . import _swigfaiss
ImportError: /sw/eb/sw/GCCcore/12.3.0/lib64/libstdc++.so.6: version `CXXABI_1.3.15' not found (required by /scratch/user/franciscotorres2124/.conda/envs/hktex/lib/python3.11/site-packages/faiss/../../.././libcuvs.so)

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "/scratch/user/franciscotorres2124/research/hktex/splatting_script/benchmarks/compare_rendering.py", line 104, in worker
    trainer=hktex.find(cfg.trainer_type)(cfg.trainer,data,renderer_cfg=cfg.renderer)
            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/scratch/user/franciscotorres2124/research/hktex/hktex/utils/base.py", line 92, in __init__
    self._configure(*args, **kwargs)
  File "/scratch/user/franciscotorres2124/research/hktex/hktex/utils/base.py", line 95, in _configure
    self.configure(*args, **kwargs)
  File "/scratch/user/franciscotorres2124/research/hktex/hktex/trainers/uv_texture.py", line 40, in configure
    super().configure(datamodule, **kwargs)
  File "/scratch/user/franciscotorres2124/research/hktex/hktex/trainers/base.py", line 101, in configure
    self.eigalbo_interp = EigenAlboClass(self.cfg.eigen_albo, self.mesh)
                          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/scratch/user/franciscotorres2124/research/hktex/hktex/utils/base.py", line 92, in __init__
    self._configure(*args, **kwargs)
  File "/scratch/user/franciscotorres2124/research/hktex/hktex/utils/base.py", line 95, in _configure
    self.configure(*args, **kwargs)
  File "/scratch/user/franciscotorres2124/research/hktex/hktex/modules/eigen_albo_knn.py", line 54, in configure
    self.faiss_index = knn_heat.FaissGpuFlatIndex(self.cfg.faiss)
                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/scratch/user/franciscotorres2124/research/hktex/hktex/knn_heat/knn_heat/faiss_knn.py", line 45, in __init__
    raise RuntimeError(
RuntimeError: FAISS with GPU support is required. Install faiss-gpu and ensure CUDA is available. Also ensure faiss.contrib.torch_utils is importable.

```
| hybrid | preview | — | — | — | — |

Full frame wall timing includes fresh geometry/scene preparation, rendering and GPU completion. Images are saved outside frame timing. Native follows the original renderer cache flush/reset lifecycle. Warmup frames are excluded from medians; first-frame time is separate. Worker setup/checkpoint loading and full process times remain in receipts. Torch memory excludes Mitsuba/Dr.Jit/OptiX allocations; it is not a complete renderer VRAM comparison. Frames cycle recorded views; these are not per-view medians.
