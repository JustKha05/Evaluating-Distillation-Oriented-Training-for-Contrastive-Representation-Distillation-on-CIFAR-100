"""Restricted loader for trusted official teachers with legacy NumPy scalars."""
import numpy as np
import torch


def load_teacher_weights(path):
    # NumPy 2 renamed core to _core. Explicit aliases cover old checkpoint names.
    core = np._core if hasattr(np, '_core') else np.core
    scalar = core.multiarray.scalar
    allowed = [(scalar, 'numpy.core.multiarray.scalar'),
               (scalar, 'numpy._core.multiarray.scalar'), np.dtype]
    allowed += list({type(np.dtype(t)) for t in
                     (np.float16, np.float32, np.float64, np.int8, np.int16,
                      np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64, np.bool_)})
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    weights = checkpoint.get('model') if isinstance(checkpoint, dict) else None
    if not isinstance(weights, dict) or not weights or not all(
            isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in weights.items()):
        raise ValueError('Expected official checkpoint with tensor model state_dict')
    return weights
