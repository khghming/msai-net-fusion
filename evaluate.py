"""
在测试集上评估模型，输出 CSV 和整体均值。

用法:
    python evaluate.py --ckpt runs/msai_net/best.pth --data_root data/CAVE_processed \
                       --split test --out results/msai_net.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import h5py
import numpy as np
import torch

from metrics import all_metrics
from models.msai_net import MSAINet


def load_model(ckpt_path: str, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt['cfg']
    m = cfg['model']
    model = MSAINet(
        pan_channels=1,
        ms_channels=cfg['data']['ms_bands'],
        hs_channels=cfg['data']['hs_bands'],
        base_channels=m.get('base_channels', 64),
        fusion_channels=m.get('fusion_channels', 128),
        num_resblocks=m.get('num_resblocks', 2),
        num_heads=m.get('num_heads', 8),
        use_multiscale=m.get('use_multiscale', True),
        use_transformer=m.get('use_transformer', True),
        use_freqdecomp=m.get('use_freqdecomp', True),
        use_cbam=m.get('use_cbam', True),
    ).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return model, cfg


@torch.no_grad()
def run(model, data_root: Path, split: str, device, scale_hs: int):
    records = []
    files = sorted((data_root / split).glob('*.h5'))
    for fp in files:
        with h5py.File(fp, 'r') as f:
            pan = torch.from_numpy(np.array(f['pan'])).float().to(device)
            ms = torch.from_numpy(np.array(f['ms'])).float().to(device)
            lr_hs = torch.from_numpy(np.array(f['lr_hs'])).float().to(device)
            gt = np.array(f['gt'])[0]       # (C,H,W)
        pred = model(pan, ms, lr_hs).clamp(0, 1)[0].cpu().numpy()
        m = all_metrics(pred, gt, ratio=scale_hs)
        m['scene'] = fp.stem
        records.append(m)
        print(f'{fp.stem:20s} ' + '  '.join(f'{k}={m[k]:.4f}'
              for k in ('PSNR', 'SSIM', 'SAM', 'ERGAS', 'CC')))
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data_root', default='data/CAVE_processed')
    ap.add_argument('--split', default='test')
    ap.add_argument('--out', default='results/eval.csv')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, cfg = load_model(args.ckpt, device)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    recs = run(model, Path(args.data_root), args.split, device,
               cfg['data']['scale_hs'])

    # 写 CSV
    keys = ['scene', 'PSNR', 'SSIM', 'SAM', 'ERGAS', 'CC']
    with open(out_path, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in recs:
            w.writerow({k: r[k] for k in keys})
    # 汇总
    means = {k: float(np.mean([r[k] for r in recs])) for k in keys[1:]}
    print('=' * 40)
    print('Mean: ' + '  '.join(f'{k}={v:.4f}' for k, v in means.items()))
    print(f'CSV → {out_path}')


if __name__ == '__main__':
    main()
