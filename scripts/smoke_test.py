"""Exercise the public train/test/speed/inference CLIs on a tiny generated sample.

Uses full training losses and evaluation metrics. VGG/AlexNet/LPIPS weights
must be cached or downloadable, just as for normal training and evaluation.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
import yaml


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--output', type=Path,
                        help='Directory for configs, logs, checkpoints, and the report')
    args = parser.parse_args()
    work = args.output.resolve() if args.output else Path(tempfile.mkdtemp(prefix='livemore_cli_'))
    work.mkdir(parents=True, exist_ok=True)
    if (work / 'report.json').exists():
        raise FileExistsError(f'Use a fresh output directory: {work}')
    sample = work / 'data/sample'
    (sample / 'lq_sequence').mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for filename in ('gt.png', 'ref.png'):
        Image.fromarray(rng.integers(0, 256, (64, 96, 3), dtype=np.uint8)).save(sample / filename)
    for frame in range(9):
        Image.fromarray(rng.integers(0, 256, (32, 48, 3), dtype=np.uint8)).save(
            sample / 'lq_sequence' / f'{frame:03d}.png')
    env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    results = []

    def run(label, script, arguments):
        command = [sys.executable, str(ROOT / script), *map(str, arguments)]
        log = work / f'{label}.log'
        print(f'Running {label}; log: {log}', flush=True)
        with log.open('w') as stream:
            process = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        results.append({'check': label, 'command': command, 'exit_code': process.returncode, 'log': str(log)})
        if process.returncode:
            print(log.read_text()[-6000:], file=sys.stderr)
            raise RuntimeError(f'{label} failed; inspect {log}')

    def config_file(label, config):
        path = work / f'{label}.yml'
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        return path

    def prepare_config(config, label):
        config['name'] = f'smoke_{label}'
        config['num_gpu'] = int(args.device == 'cuda')
        config['path']['root'] = str(work / 'outputs')
        for data in config['datasets'].values():
            data['dataroot'] = str(sample.parent)
            data.pop('val_long_edge', None)
        return config

    train = yaml.safe_load((ROOT / 'options/train/LiveSpectrum/train_livemore.yml').read_text())
    prepare_config(train, 'train')
    train['datasets']['train'].update(num_worker_per_gpu=0, prefetch_mode=None, pin_memory=False)
    train['train']['total_iter'] = 2
    train['train']['scheduler']['periods'] = [2]
    train['val'].update(val_freq=2, save_img=True)
    train['logger'].update(print_freq=1, save_checkpoint_freq=2, use_tb_logger=False)
    run('train', 'train.py', ['-opt', config_file('train', train), '--launcher', 'none'])
    weights = work / 'outputs/experiments/smoke_train/models/net_g_2.pth'
    assert weights.is_file(), 'Training did not save the step-2 checkpoint'

    for split in ('LiveSpectrum', 'Apple', 'OPPO'):
        test = yaml.safe_load((ROOT / f'options/test/{split}/test_livemore.yml').read_text())
        prepare_config(test, f'test_{split}')
        # Exercise strict loading of the release weights for each dataset.
        name = 'livespectrum' if split == 'LiveSpectrum' else split.lower()
        provided = ROOT / f'pretrained/livemore_{name}.pth'
        test['path']['pretrain_network_g'] = str(provided if provided.exists() else weights)
        run(f'test_{split}', 'test.py', ['-opt', config_file(f'test_{split}', test)])
    speed = yaml.safe_load((ROOT / 'options/test/test_speed.yml').read_text())
    prepare_config(speed, 'speed')
    speed['path']['pretrain_network_g'] = str(weights)
    speed['val'].update(times_per_img=2, num_img=1, fix_img_size=[64, 96])
    run('speed', 'test_speed.py', ['-opt', config_file('speed', speed)])
    run('inference', 'inference.py', ['--input', sample, '--weights', weights,
                                     '--output', work / 'inference.png', '--device', args.device])
    with Image.open(work / 'inference.png') as image:
        assert image.size == (96, 64)
    report = {'device': args.device, 'data': 'one generated sample', 'training_steps': 2,
              'full_losses_and_metrics': True, 'checks': results,
              'limits': 'This checks CLI integration, not full-dataset accuracy or GPU memory usage.'}
    (work / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'PASS all CLI checks. Report: {work / "report.json"}', flush=True)


if __name__ == '__main__':
    main()
