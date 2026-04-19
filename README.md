# MSAI-Net: Multi-Scale Attention Integrated Network for PAN-MS-HS Image Fusion

> An undergraduate thesis project at Hohai University. End-to-end deep learning network for integrated fusion of panchromatic (PAN), multispectral (MS), and hyperspectral (HS) remote sensing images.

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch 1.12+](https://img.shields.io/badge/PyTorch-1.12%2B-red.svg)](https://pytorch.org/)
[![Status: thesis project](https://img.shields.io/badge/status-thesis%20project-green.svg)]()

---

## Highlights

- **End-to-end three-modality fusion**: takes PAN (1 band, HR), MS (4 bands, MR), LR HS (31 bands, LR) and outputs HR HS (31 bands)
- **Hybrid backbone**: parallel branches for multi-scale dilated convolution + windowed Transformer + frequency decomposition
- **Hybrid loss**: L1 + Spectral Angle Mapper (SAM) + SSIM
- **Verified results on CAVE dataset** (500 epochs, test set 3 scenes mean):

| Metric | Value |
|---|---|
| **PSNR** | **48.48 dB** |
| **SSIM** | **0.9950** |
| **SAM** (degrees) | **1.96** |
| **ERGAS** | **0.94** |
| **CC** | **0.9994** |

---

## Background

This project re-implements (with simplifications) the architecture proposed in:

> Meng X C, Meng X J, Liu Q, Li S T. **MGFEI-Net: Multiscale Grouping Feedback Embedded Integrated Network for Panchromatic, Multispectral, and Hyperspectral Image Fusion.** *IEEE TGRS*, 2023, 61: 1-16. DOI: 10.1109/TGRS.2023.3326814

The original authors did not release source code. This project re-implements the architecture from the paper using PyTorch as a baseline, then extends it with a window-based self-attention module (inspired by [MSST-Net, Jia et al. 2023](https://doi.org/10.1016/j.inffus.2023.03.011)) and CBAM dual attention.

---

## Project structure

```
.
├── models/
│   ├── msai_net.py           Proposed network (~1.76M params)
│   ├── modules.py            ResBlock / CBAM / MultiScale / Transformer / FreqDecomp
│   └── baselines/
│       ├── unet_baseline.py        Plain U-Net fusion baseline
│       ├── mgfei_simplified.py     MGFEI-Net (simplified re-implementation)
│       └── msst_simplified.py      MSST-Net (simplified re-implementation)
├── datasets/
│   ├── synthetic.py          Wald-protocol synthetic data generator
│   └── cave_like.py          HDF5 dataset loader
├── losses.py                 L1 + SAM + SSIM hybrid loss
├── metrics.py                PSNR / SSIM / SAM / ERGAS / CC
├── train.py                  Main training script
├── evaluate.py               Test-set evaluation
├── visualize.py              Generate RGB / error / spectrum figures
├── compare_baselines.py      One-shot baseline comparison
├── run_ablation.py           One-shot ablation study
├── configs/                  YAML configs (default + 4 ablations)
├── runs/msai_net/best.pth    Pre-trained model checkpoint (6.9 MB)
├── figures/                  Generated thesis figures
└── results/                  Evaluation CSVs
```

---

## Quick start

### 1. Setup

```bash
# Clone
git clone https://github.com/<your-username>/msai-net-fusion.git
cd msai-net-fusion

# Install dependencies
pip install -r requirements.txt
```

Requires Python 3.9+, PyTorch 1.12+, ~2 GB RAM minimum. CUDA GPU recommended for training.

### 2. Run inference with the pre-trained model (no data download needed)

The pre-trained `best.pth` ships with the repo. To verify it on a synthetic input:

```bash
python -c "
import torch
from models.msai_net import MSAINet
ckpt = torch.load('runs/msai_net/best.pth', map_location='cpu', weights_only=False)
m = MSAINet(hs_channels=31, ms_channels=4)
m.load_state_dict(ckpt['state_dict'])
print('Model loaded. Best val PSNR:', ckpt.get('metrics', {}).get('PSNR'))
"
```

### 3. Train from scratch on CAVE dataset

```bash
# Download CAVE dataset (~388 MB)
mkdir -p data && cd data
curl -O https://cave.cs.columbia.edu/old/databases/multispectral/zip/complete_ms_data.zip
unzip complete_ms_data.zip -d CAVE_raw
cd ..

# Preprocess: synthesize PAN/MS/LR-HS triples via Wald protocol
python datasets/synthetic.py \
  --src data/CAVE_raw \
  --out data/CAVE_processed \
  --scale_ms 2 --scale_hs 4 --ms_bands 4 \
  --patch_size 16 --stride 16

# Train (default 500 epochs, ~5 hours on RTX 3060)
python train.py --config configs/default.yaml

# Evaluate on test set
python evaluate.py --ckpt runs/msai_net/best.pth --split test --out results/eval.csv

# Generate visualization figures
python visualize.py --ckpt runs/msai_net/best.pth --out figures/
```

### 4. Comparison and ablation studies

```bash
# Compare against U-Net, MGFEI-simple, MSST-simple
python compare_baselines.py --config configs/default.yaml --epochs 200 \
  --out results/compare.csv

# Ablation: full vs. (no MultiScale | no Transformer | no CBAM | no FreqDecomp)
python run_ablation.py --config configs/default.yaml --epochs 200 \
  --out results/ablation.csv
```

---

## Architecture overview

```
Input:
  PAN: (B, 1,   H,   W   )    HR panchromatic
  MS:  (B, 4,   H/2, W/2 )    MR multispectral
  HS:  (B, 31,  H/4, W/4 )    LR hyperspectral

Three-branch encoder
  PAN  ─► Conv → ResBlock×2 ─┐
  MS   ─► Upsample → ResBlock×2 ─┼─► Concat → 1×1 Conv (128 ch)
  HS   ─► Upsample → ResBlock×2 ─┘                    │
                                                      ▼
                              ┌── Multi-Scale Block (dilated 1/2/4)
                              ├── Window Transformer (8-head MHSA)
                              └── Freq-Decomp Block (low/high + CBAM)
                                       │
                                       ▼
                                 Fusion + CBAM
                                       │
                                       ▼
                          Decoder → Long-skip from HS upsample

Output: (B, 31, H, W)    HR hyperspectral
```

---

## Citation

If this code helps your research, please cite the underlying paper that inspired the architecture:

```bibtex
@article{meng2023mgfei,
  title={MGFEI-Net: Multiscale Grouping Feedback Embedded Integrated Network
         for Panchromatic, Multispectral, and Hyperspectral Image Fusion},
  author={Meng, Xiangchao and Meng, Xiangjun and Liu, Qiang and Li, Shutao},
  journal={IEEE Transactions on Geoscience and Remote Sensing},
  year={2023},
  volume={61},
  pages={1--16},
  doi={10.1109/TGRS.2023.3326814}
}
```

---

## License

MIT License. Free for academic and personal use.

---

## Disclaimer

This is an undergraduate thesis project. Code is offered as-is for educational reference. The architecture is a simplified re-implementation of MGFEI-Net with modifications inspired by MSST-Net; it is not the official implementation of either paper.
