"""
可视化：论文第 4 章用图。

- RGB 伪彩对比（GT / LR / 本文 / 各 baseline）
- 误差图（|pred - gt| 归一化热力图）
- 光谱曲线对比（在选定像素位置）

用法:
    python visualize.py --ckpt runs/msai_net/best.pth \
                        --data_root data/CAVE_processed --split test \
                        --out figures/
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from evaluate import load_model


def to_rgb(hs: np.ndarray, bands=(20, 10, 3)) -> np.ndarray:
    """从 HS 多波段选 3 个作为 RGB 伪彩。bands 对应 (R, G, B) 波段索引。"""
    r = hs[bands[0]]
    g = hs[bands[1]]
    b = hs[bands[2]]
    rgb = np.stack([r, g, b], axis=-1)
    # 2% 截断拉伸
    lo, hi = np.percentile(rgb, [2, 98])
    rgb = np.clip((rgb - lo) / max(hi - lo, 1e-6), 0, 1)
    return rgb


@torch.no_grad()
def run(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, cfg = load_model(args.ckpt, device)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(Path(args.data_root, args.split).glob('*.h5'))
    if not files:
        raise RuntimeError(f'{args.data_root}/{args.split} 下没有 .h5')

    for fp in files[:args.num_scenes]:
        with h5py.File(fp, 'r') as f:
            pan = torch.from_numpy(np.array(f['pan'])).float().to(device)
            ms = torch.from_numpy(np.array(f['ms'])).float().to(device)
            lr_hs = torch.from_numpy(np.array(f['lr_hs'])).float().to(device)
            gt = np.array(f['gt'])[0]

        pred = model(pan, ms, lr_hs).clamp(0, 1)[0].cpu().numpy()
        # LR 上采样作基线
        import torch.nn.functional as F
        lr_up = F.interpolate(lr_hs, size=gt.shape[-2:], mode='bilinear',
                              align_corners=False)[0].cpu().numpy()

        # 图 1: RGB 对比
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax, img, title in zip(axes,
                                   [gt, lr_up, pred],
                                   ['GT', 'LR upsample', 'MSAI-Net (ours)']):
            ax.imshow(to_rgb(img))
            ax.set_title(title, fontsize=12)
            ax.axis('off')
        fig.tight_layout()
        fig.savefig(out_dir / f'{fp.stem}_rgb.png', dpi=200, bbox_inches='tight')
        plt.close(fig)

        # 图 2: 误差图（MAE 按像素）
        err_lr = np.abs(lr_up - gt).mean(axis=0)
        err_pred = np.abs(pred - gt).mean(axis=0)
        vmax = max(err_lr.max(), err_pred.max())
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for ax, err, title in zip(axes,
                                   [err_lr, err_pred],
                                   ['LR upsample', 'MSAI-Net (ours)']):
            im = ax.imshow(err, cmap='hot', vmin=0, vmax=vmax)
            ax.set_title(f'{title}\nmean MAE={err.mean():.4f}')
            ax.axis('off')
        fig.colorbar(im, ax=axes.tolist(), fraction=0.03)
        fig.savefig(out_dir / f'{fp.stem}_err.png', dpi=200, bbox_inches='tight')
        plt.close(fig)

        # 图 3: 光谱曲线（取中心像素）
        h, w = gt.shape[-2:]
        cy, cx = h // 2, w // 2
        xs = np.arange(gt.shape[0])
        plt.figure(figsize=(6, 4))
        plt.plot(xs, gt[:, cy, cx], 'k-',  label='GT', lw=1.5)
        plt.plot(xs, lr_up[:, cy, cx], 'b--', label='LR upsample', lw=1.0)
        plt.plot(xs, pred[:, cy, cx],  'r-.', label='MSAI-Net',    lw=1.2)
        plt.xlabel('Band index')
        plt.ylabel('Reflectance')
        plt.title(f'Spectral curve @ pixel ({cy},{cx})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / f'{fp.stem}_spectrum.png', dpi=200,
                    bbox_inches='tight')
        plt.close()

        print(f'[done] {fp.stem} → {out_dir}/{fp.stem}_{{rgb,err,spectrum}}.png')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data_root', default='data/CAVE_processed')
    ap.add_argument('--split', default='test')
    ap.add_argument('--out', default='figures/')
    ap.add_argument('--num_scenes', type=int, default=3)
    args = ap.parse_args()
    run(args)


if __name__ == '__main__':
    main()
