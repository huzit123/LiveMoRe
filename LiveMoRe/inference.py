"""Enhance a single Live Photo sample without requiring a ground-truth image."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from models.archs import LiveMoRe


def read_rgb(path):
    with Image.open(path) as image:
        rgb = np.array(image.convert('RGB'), dtype=np.float32) / 255.0
    return torch.from_numpy(rgb).permute(2, 0, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True,
                        help='Folder containing ref.png and lq_sequence/*.png (nine frames)')
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    paths = sorted((args.input / 'lq_sequence').glob('*.png'))
    if len(paths) != 9:
        raise ValueError(f'Expected exactly nine LQ frames, found {len(paths)}')
    lq = torch.cat([read_rgb(path) for path in paths], dim=0)[None].to(args.device)
    reference = read_rgb(args.input / 'ref.png')[None].to(args.device)
    network = LiveMoRe(use_checkpoint=False).to(args.device).eval()
    network.load_state_dict(torch.load(args.weights, map_location='cpu', weights_only=True), strict=True)
    with torch.inference_mode():
        restored, _ = network(lq, reference)
    restored = restored[0].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(restored).save(args.output)
    print(f'Saved enhanced frame to {args.output}')


if __name__ == '__main__':
    main()
