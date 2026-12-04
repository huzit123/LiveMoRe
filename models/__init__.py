"""Load training/evaluation dependencies only when a model wrapper is requested."""
from importlib import import_module


def create_model(opt):
    wrappers = {'TrainModel': 'train_model', 'TestModel': 'test_model'}
    name = opt['model_type']
    if name not in wrappers:
        raise ValueError(f'Unknown model wrapper: {name}')
    return getattr(import_module(f'models.{wrappers[name]}'), name)(opt)
