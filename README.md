# LiveMoRe

Official implementation of **Beyond the Cover: Motion Alignment Meets Reference-Guided Refinement for Live Photo Enhancement**.

Live Photos capture a high-quality cover photo together with a short video clip. Reselecting a video frame as the cover often sacrifices texture detail, dynamic range, and color quality. **LiveMoRe**, a **Motion-aware Reference Refinement Network**, restores the reselected frame using its temporal neighbors and a high-quality reference image.

<p align="center">
  <a href="imgs/task_dataset_overview.png"><img src="imgs/task_dataset_overview.png" alt="Live Photo enhancement challenges and LiveSpectrum-1.6K examples across daytime, nighttime, static scenes, object motion, and camera motion" width="100%"></a>
</p>
<p align="center"><em>Figure 1. Live Photo enhancement challenges and dataset diversity. (a) Inter-frame motion and photometric differences between the reference and reselected frame. (b) LiveSpectrum-1.6K covers diverse lighting conditions, scene content, and motion patterns.</em></p>

## Highlights

- We propose **LiveMoRe**, a Motion-aware Reference Refinement Network for **Live Photo enhancement**.
- We build **LiveSpectrum-1.6K**, a real-world dataset containing **1,605 Live Photos** across diverse smartphones, scenes, motion patterns, and daytime and nighttime lighting.
- We restore reselected cover frames with:
  - multi-scale temporal alignment and fusion,
  - reference texture retrieval and local correspondence refinement,
  - HVI-based dual-branch intensity and color modulation.

## Method Overview

<p align="center">
  <a href="imgs/framework.png"><img src="imgs/framework.png" alt="LiveMoRe framework: multi-scale temporal alignment and fusion, reference texture aggregation, and HVI dual-branch photometric modulation" width="100%"></a>
</p>
<p align="center"><em>Figure 2. LiveMoRe progressively resolves temporal misalignment, refines reference correspondences through learned sampling offsets, and decouples intensity and color modulation for Live Photo enhancement.</em></p>

## Dataset

**LiveSpectrum-1.6K** contains 535 groups of three Live Photos. Cross-recording reference assignment pairs each input video with a reference cover from another recording of the same scene. The dataset is split by group into **1,284 training samples** and **321 test samples**.

Each input contains nine consecutive low-quality frames, with the fifth frame as the target. GT and reference images have resolution 1024 × 768 or 768 × 1024; LQ frames have resolution 512 × 384 or 384 × 512. Ground truth is constructed by aligning the input recording's cover photo to the selected video frame.

Download **LiveSpectrum-1.6K** from Baidu Netdisk:

[Download LiveSpectrum-1.6K (LiveSpectrum-1.zip)](https://pan.baidu.com/s/1SoyvPGMswzTScbcIbAMrhw?pwd=m35w)

Extraction code: `m35w`.

Organize the prepared data as follows:

```text
datasets/
├── LiveSpectrum-1.6K/
│   ├── train_pairs/
│   │   └── 000001/
│   │       ├── gt.png
│   │       ├── ref.png
│   │       └── lq_sequence/
│   │           ├── 000.png
│   │           ├── ...
│   │           └── 008.png
│   └── test_pairs/
│       └── ...
└── Live2K/
    ├── apple/
    │   ├── train_pairs/
    │   └── test_pairs/
    └── oppo/
        ├── train_pairs/
        └── test_pairs/
```

- `gt.png`: aligned high-quality target for training and evaluation.
- `ref.png`: high-quality reference image.
- `lq_sequence/`: exactly nine RGB PNG frames; filenames must sort in temporal order.

Use the same sample layout for all three datasets. Set `datasets.*.dataroot` in the corresponding YAML files to your local prepared data. Images should have reference/GT height and width divisible by 8 and at least 64 pixels. The loader reads prepared samples directly; training augmentation applies consistent flips and rotations to the entire sample.

## Qualitative Results

### LiveSpectrum-1.6K

Comparison with SwinIR, BurstM, MRefSR, and LPENet on three scenes from LiveSpectrum-1.6K. The red boxes in the input images mark the regions shown in the enlarged results; PSNR values are reported above each method's output.

<p align="center">
  <a href="imgs/qualitative_livespectrum.png"><img src="imgs/qualitative_livespectrum.png" alt="LiveSpectrum-1.6K visual comparison: reference, input, SwinIR, BurstM, MRefSR, LPENet, LiveMoRe, and ground truth for a figurine, a flag, and a building" width="100%"></a>
</p>
<p align="center"><em>Figure 3. Visual comparison on LiveSpectrum-1.6K. LiveMoRe improves texture recovery and appearance consistency across the three examples.</em></p>

### Live2K

Comparison with LPENet on flower and building scenes from Live2K. Enlarged crops show differences in flower color, leaf veins, and brick textures. Columns in each group show GT, LPENet, and LiveMoRe (Ours).

<p align="center">
  <a href="imgs/qualitative_live2k.png"><img src="imgs/qualitative_live2k.png" alt="Live2K visual comparison of ground truth, LPENet, and LiveMoRe, with enlarged flower, leaf, and brick texture details" width="100%"></a>
</p>
<p align="center"><em>Figure 4. Visual comparison with LPENet on Live2K, including full images and enlarged detail crops.</em></p>

## Repository Structure

```text
LiveMoRe/
├── data/                             # LivePhotoDataset and dataloaders
├── models/
│   ├── archs/
│   │   ├── livemore_arch.py           # LiveMoRe, refinement, reconstruction
│   │   ├── mtaf.py                    # Multi-scale temporal alignment and fusion
│   │   ├── rta.py                     # Local refinement, SWCA, texture fusion
│   │   ├── reference_retrieval.py      # Top-K reference window retrieval
│   │   ├── hdpm.py                    # HVI dual-branch photometric modulation
│   │   ├── hvi_transform.py           # RGB-to-HVI conditioning
│   │   └── checkpoint.py              # Legacy checkpoint name conversion
│   ├── losses/                       # Reconstruction and enhancement losses
│   ├── train_model.py                # Training wrapper
│   └── test_model.py                 # Evaluation wrapper
├── options/
│   ├── train/{LiveSpectrum,Apple,OPPO}/train_livemore.yml
│   ├── test/{LiveSpectrum,Apple,OPPO}/test_livemore.yml
│   └── test/test_speed.yml
├── pretrained/                       # Model weights
├── scripts/convert_hb_checkpoint.py
├── inference.py                      # Inference without GT
├── train.py
├── test.py
├── test_speed.py
└── requirements.txt
```

## Installation

Create a clean environment and enter the repository root:

```bash
conda create -n livemore python=3.11 -y
conda activate livemore
cd LiveMoRe
```

Install a matching PyTorch/torchvision pair for your CUDA version. For example:

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## Pretrained Models

Place the corresponding model weights at:

```text
pretrained/livemore_livespectrum.pth
pretrained/livemore_apple.pth
pretrained/livemore_oppo.pth
```

Set `path.pretrain_network_g` in a test config to use a different location.

## Before Running

Run all commands from the `LiveMoRe/` repository root with the installed environment active. The YAML files use relative paths, so prepare the dataset folders shown above (or edit every relevant `dataroot`). Testing also requires the corresponding weights in `pretrained/`.

The training, evaluation, and speed configs default to `num_gpu: 1`. They require a working CUDA driver and a CUDA-enabled PyTorch build. Check your environment before launching:

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('BF16:', torch.cuda.is_bf16_supported())"
```

## Training

After completing the setup above, train on LiveSpectrum-1.6K:

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  -opt options/train/LiveSpectrum/train_livemore.yml --launcher none
```

Train on the Live2K Apple or OPPO split:

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  -opt options/train/Apple/train_livemore.yml --launcher none

CUDA_VISIBLE_DEVICES=0 python train.py \
  -opt options/train/OPPO/train_livemore.yml --launcher none
```

The default setup uses a single GPU, batch size 1, and 100K iterations. Adam uses β₁ = 0.9, β₂ = 0.99, and zero weight decay. Cosine annealing decreases the learning rate from 3 × 10⁻⁴ to 4 × 10⁻⁶. BF16 mixed precision, activation checkpointing, and gradient clipping at norm 1.0 are enabled.

The training objective combines final-image L1 reconstruction, intermediate RGB enhancement, and auxiliary temporal alignment losses. Intermediate MSE, SSIM, perceptual, and style weights are 10, 0.5, 0.005, and 0.001. Temporal photometric, smoothness/boundary, and residual-offset weights are 0.01, 0.001, and 0.0001.

Training outputs are saved under:

```text
checkpoint/experiments/<experiment_name>/
```

## Testing

Evaluate on LiveSpectrum-1.6K:

```bash
CUDA_VISIBLE_DEVICES=0 python test.py \
  -opt options/test/LiveSpectrum/test_livemore.yml
```

Evaluate on Live2K:

```bash
CUDA_VISIBLE_DEVICES=0 python test.py -opt options/test/Apple/test_livemore.yml
CUDA_VISIBLE_DEVICES=0 python test.py -opt options/test/OPPO/test_livemore.yml
```

PSNR and SSIM are evaluated on the Y channel of YCbCr; LPIPS uses RGB images and AlexNet. The Live2K configs use `val_long_edge: 3072` to match the prepared evaluation setting. The LiveSpectrum config evaluates at the prepared resolution.

Run speed evaluation:

```bash
CUDA_VISIBLE_DEVICES=0 python test_speed.py -opt options/test/test_speed.yml
```

Results and logs are saved under:

```text
results/results/<experiment_name>/
```

## Inference on Your Own Live Photos

Prepare `ref.png` and `lq_sequence/000.png` through `008.png` in one folder. Ground truth is not required:

```bash
CUDA_VISIBLE_DEVICES=0 python inference.py \
  --input examples/sample \
  --weights pretrained/livemore_livespectrum.pth \
  --output results/enhanced.png
```

## Citation

**Beyond the Cover: Motion Alignment Meets Reference-Guided Refinement for Live Photo Enhancement**.

BibTeX and publication links will be added with the public paper release.

## Keywords

Live Photo, image enhancement, reference-guided restoration, temporal alignment, HVI, LiveMoRe, LiveSpectrum-1.6K.
