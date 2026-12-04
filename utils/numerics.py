"""Reject non-finite values before they reach optimizers or image conversion."""

import torch


def named_tensors(value, prefix=''):
    if torch.is_tensor(value):
        if value.is_floating_point() or value.is_complex():
            yield prefix, value
    elif isinstance(value, dict):
        for key, child in value.items():
            yield from named_tensors(child, f'{prefix}.{key}')
    elif isinstance(value, (tuple, list)):
        for index, child in enumerate(value):
            yield from named_tensors(child, f'{prefix}.{index}')


def require_finite(tensors, context):
    tensors = [(name, tensor.detach()) for name, tensor in tensors
               if tensor.is_floating_point() or tensor.is_complex()]
    # Group by device so CPU step counters and CUDA optimizer moments can coexist.
    groups = {}
    for name, tensor in tensors:
        groups.setdefault(tensor.device, []).append((name, tensor))
    for group in groups.values():
        flags = torch.stack([torch.isfinite(tensor).all() for _, tensor in group])
        if not flags.all().item():
            details = []
            for valid, (name, tensor) in zip(flags.tolist(), group):
                if not valid:
                    details.append(
                        f'{name} (dtype={tensor.dtype}, shape={tuple(tensor.shape)}, '
                        f'nan={torch.isnan(tensor).sum().item()}, '
                        f'inf={torch.isinf(tensor).sum().item()})')
            raise FloatingPointError(f'{context}: non-finite values in ' + '; '.join(details))
