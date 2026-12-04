# Command verification

Verified on 2026-12-04 with Python 3.11, PyTorch 2.5.1, and CPU execution.

| Entry point | Check | Result |
| --- | --- | --- |
| `train.py` | LiveSpectrum training config adapted to one generated sample, CPU, and two iterations; full L1, MSE, SSIM, VGG perceptual/style, and temporal losses retained | Passed; weights and training state saved; validation completed |
| `test.py` | LiveSpectrum test config, generated sample, released LiveSpectrum weights, PSNR/SSIM/LPIPS | Passed |
| `test.py` | Apple test config, generated sample, released Apple weights, PSNR/SSIM/LPIPS | Passed |
| `test.py` | OPPO test config, generated sample, released OPPO weights, PSNR/SSIM/LPIPS | Passed |
| `test_speed.py` | One generated sample, two forward passes at 64 × 96 | Passed |
| `inference.py` | Generated sample and checkpoint saved by the training check | Passed; RGB output at 96 × 64 |

Reproduce the checks from the repository root:

```bash
python scripts/smoke_test.py --device cpu
```

The script prints the output directory containing every generated YAML, command log, and `report.json`. It retains the full loss and metric setup, including pretrained VGG/AlexNet/LPIPS weights, which must be cached or downloadable.

These checks adapt the data paths, device, and run length. They do not run the default 100K training schedule or full-dataset evaluation. CUDA, BF16, and production-resolution GPU memory consumption have not been verified in this session because no functioning NVIDIA driver is available.

The README commands require an active environment, prepared dataset paths, and model weights for evaluation. Their default configs select a GPU; they are not CPU commands.
