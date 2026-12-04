"""LiveMoRe network factory."""
from .livemore_arch import LiveMoRe


def define_network(opt):
    config = dict(opt)
    name = config.pop('type')
    if name != 'LiveMoRe':
        raise ValueError(f'Expected network type LiveMoRe, got {name}')
    return LiveMoRe(**config)
