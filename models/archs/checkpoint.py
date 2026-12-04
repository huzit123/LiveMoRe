"""Translate HB parameter names to the paper's LiveMoRe module hierarchy."""
from collections import OrderedDict


HB_TO_LIVEMORE = {
    'content_extractor': 'reference_encoder',
    'fusion': 'mtaf',
    'reorder': 'rta.retrieval',
    'ref_align': 'rta.local_refinement',
    'cross_atten': 'rta.swca',
    'restore_fusion': 'rta.texture_fusion',
    'enhancer': 'hdpm',
    'body': 'refinement.body',
    'conv_after_body': 'refinement.conv',
    'upconv1': 'reconstruction.upconv1',
    'upconv2': 'reconstruction.upconv2',
    'conv_hr': 'reconstruction.conv_hr',
    'conv_last': 'reconstruction.conv_last',
}


def rename_hb_state_dict(state_dict):
    """Rename keys only; reject ambiguous collisions and retain strict loading.

    Accept raw state dictionaries, optional DDP prefixes, and common params /
    params_ema containers. Tensor values and shapes are left intact.
    """
    for container in ('params_ema', 'params', 'state_dict'):
        if container in state_dict and isinstance(state_dict[container], dict):
            state_dict = state_dict[container]
            break
    renamed = OrderedDict()
    for key, value in state_dict.items():
        if key.startswith('module.'):
            key = key[len('module.'):]
        prefix, separator, suffix = key.partition('.')
        key = HB_TO_LIVEMORE.get(prefix, prefix) + separator + suffix
        if key in renamed:
            raise ValueError(f'Duplicate parameter after HB conversion: {key}')
        renamed[key] = value
    return renamed
