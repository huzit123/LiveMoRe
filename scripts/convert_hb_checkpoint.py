"""Convert an HB checkpoint to LiveMoRe names after strict architecture validation."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from models.archs import LiveMoRe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f'Refusing to overwrite {args.output}')
    model = LiveMoRe()
    weights = torch.load(args.input, map_location='cpu', weights_only=True)
    model.load_state_dict(weights, strict=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as stream:
        torch.save(model.state_dict(), stream)
    print(f'Saved validated LiveMoRe weights to {args.output}')


if __name__ == '__main__':
    main()
