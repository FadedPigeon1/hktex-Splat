"""Capture and restore Python, NumPy and Torch random state.

Used by the training gates so validation work leaves the training RNG stream
unchanged. torch is passed in so importing this module stays lightweight.
Main API: capture_rng, restore_rng, preserve_rng.
"""
from contextlib import contextmanager
import random


def capture_rng(torch, device):
    """Snapshot Python, NumPy, Torch CPU and (on CUDA) all-device RNG states."""
    import numpy as np
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch_cpu=torch.get_rng_state(),
                torch_cuda=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [])


def restore_rng(torch, state):
    """Restore RNG states captured by capture_rng."""
    import numpy as np
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'])
    if state['torch_cuda']:
        torch.cuda.set_rng_state_all(state['torch_cuda'])


@contextmanager
def preserve_rng(torch, device):
    state = capture_rng(torch, device)
    try:
        yield
    finally:
        restore_rng(torch, state)
