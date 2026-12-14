"""Manage portable experiment inputs, preservation checks and unique outputs.

Shared training/benchmark I/O and scheduler-independent NVIDIA GPU checks.
Main API: configure_cache, gpu_guard, VIEWS, HELDOUT_VIEWS."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import warnings

HERE = Path(__file__).resolve().parents[2] / "experiments/converse_heat_kernel_splatting"
ROOT = HERE.parents[1]
MESH = ROOT / "data/converse/prepared/converse__free.glb"
SPECTRAL = MESH.with_name("converse__free_eigen_albo_principal_curvatures.pt")
CAMERAS = ROOT / "data/converse/cameras.json"
VIEWS = ("top", "side", "three_quarter", "logo_closeup")
HELDOUT_VIEWS = ("heldout_left", "heldout_right")


def configure_cache(run_name, root=Path("/tmp/hktex_heat_kernel_splatting"), *, compiled_namespace=None):
    """Keep run workspaces unique; optionally reuse backend-specific toolchain files.

    Shared files are compiler binaries/IR and font metadata. Learned tensors,
    coefficients, visibility, checkpoints and loader workspaces are never reused.
    Legacy callers keep their original isolated-cache policy by default.
    """
    root = Path(os.environ.get("HKTEX_CACHE_ROOT", root))
    root = Path(root).resolve()
    if root.is_relative_to(ROOT) or ROOT.is_relative_to(root):
        raise ValueError("Disposable caches must be outside the repository")
    base = root / run_name
    base.mkdir(parents=True, exist_ok=False)
    compiled = base
    if compiled_namespace is not None:
        if compiled_namespace not in ('native', 'hybrid'):
            raise ValueError('Expected a native or hybrid compiler namespace')
        compiled = root / ('compiled_'+str(os.getuid())) / compiled_namespace
        compiled.mkdir(parents=True, exist_ok=True)
    mapping = {"TORCHINDUCTOR_CACHE_DIR":"inductor", "TRITON_CACHE_DIR":"triton",
        "TORCH_EXTENSIONS_DIR":"extensions", "NUMBA_CACHE_DIR":"numba", "MPLCONFIGDIR":"mpl",
        "CUDA_CACHE_PATH":"cuda", "XDG_CACHE_HOME":"xdg", "TMPDIR":"tmp", "TMP":"tmp", "TEMP":"tmp"}
    for key, folder in mapping.items():
        directory = (base if folder == 'tmp' else compiled) / folder
        directory.mkdir(exist_ok=True)
        os.environ[key] = str(directory)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    tempfile.tempdir = None
    return base


def gpu_guard():
    """Require an NVIDIA device without imposing a cluster or scheduler.

    Keep Torch imports after configure_cache in callers. Actual CUDA runtime
    initialization and the recorded device UUID remain the caller's responsibility.
    """
    if os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1"):
        raise RuntimeError("CUDA_VISIBLE_DEVICES disables GPU execution")
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("GPU execution requires an NVIDIA GPU and working nvidia-smi. "
                           "On a cluster, obtain GPU resources through your scheduler first.") from error
    if not result.stdout.strip():
        raise RuntimeError("No NVIDIA GPU was reported; CPU command previews remain available")
    if any("A100" not in s for s in result.stdout.splitlines()):
        warnings.warn("The recorded validation used an A100. Run the correctness gate on your "
                      "CUDA device before benchmarking; other GPU models are not yet validated.",
                      RuntimeWarning, stacklevel=2)
    return result.stdout.strip()
