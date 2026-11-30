"""Checkpoint transactions, RNG, environment, and upstream access."""
import importlib.metadata
import json
import os
import platform
import random
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
from .config import ROOT

sys.path.insert(0, str(ROOT / 'upstream'))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def seed_worker(_):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def capture_rng():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])


def environment():
    import torchvision
    # Import is intentional: metadata alone does not establish a compatible pair.
    return dict(python=platform.python_version(), platform=platform.platform(),
                torch=torch.__version__, torchvision=torchvision.__version__, numpy=np.__version__,
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                packages={x: importlib.metadata.version(x) for x in ('yacs', 'tensorboardX', 'tqdm', 'PyYAML', 'scipy', 'matplotlib')})


def atomic_write(path, writer):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_save(state, path):
    atomic_write(path, lambda f: torch.save(state, f))


def atomic_json(value, path):
    data = json.dumps(value, indent=2, sort_keys=True, allow_nan=False).encode('utf-8')
    atomic_write(path, lambda f: f.write(data))


def trusted_load(path):
    # Full training state contains Python/NumPy RNG objects. Only load your own checkpoints.
    return torch.load(path, map_location='cpu', weights_only=False)


@contextmanager
def run_lock(out):
    path = out / '.run.lock'
    with path.open('x', encoding='utf-8') as f:
        f.write(str(os.getpid()))
    try:
        yield
    finally:
        path.unlink()


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
