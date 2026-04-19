"""
对比实验一键脚本：训练 + 评估 MSAI-Net 和 3 个 baseline，输出对比表。

用法:
    python compare_baselines.py --config configs/default.yaml \
                                --epochs 200 --out results/compare.csv
"""
from __future__ import annotations

import argparse
import copy
import csv
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from datasets.cave_like import FusionDataset, RandomFusionDataset
from losses import HybridLoss
from metrics import all_metrics
from models.msai_net import MSAINet
from models.baselines import UNetFusion, MGFEINetSimple, MSSTNetSimple


MODEL_ZOO = {
    'MSAI-Net':    lambda cfg: MSAINet(pan_channels=1,
                                       ms_channels=cfg['data']['ms_bands'],
                                       hs_channels=cfg['data']['hs_bands']),
    'UNet':        lambda cfg: UNetFusion(ms_channels=cfg['data']['ms_bands'],
                                          hs_channels=cfg['data']['hs_bands']),
    'MGFEI-simple': lambda cfg: MGFEINetSimple(ms_channels=cfg['data']['ms_bands'],
                                               hs_channels=cfg['data']['hs_bands']),
    'MSST-simple':  lambda cfg: MSSTNetSimple(ms_channels=cfg['data']['ms_bands'],
                                              hs_channels=cfg['data']['hs_bands']),
}


def train_and_eval(name: str, model, train_loader, val_loader, cfg, device,
                   epochs: int):
    model = model.to(device)
    criterion = HybridLoss(**cfg['loss']).to(device)
    optimizer = Adam(model.parameters(), lr=cfg['optim']['lr'])
    sched = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best = 0.0
    best_metrics = None
    for ep in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            pan = batch['pan'].to(device)
            ms = batch['ms'].to(device)
            hs = batch['lr_hs'].to(device)
            gt = batch['gt'].to(device)
            optimizer.zero_grad()
            pred = model(pan, ms, hs)
            loss, _ = criterion(pred, gt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        sched.step()

        if ep % 5 == 0 or ep == epochs:
            model.eval()
            agg = {'PSNR': [], 'SSIM': [], 'SAM': [], 'ERGAS': [], 'CC': []}
            with torch.no_grad():
                for batch in val_loader:
                    pan = batch['pan'].to(device)
                    ms = batch['ms'].to(device)
                    hs = batch['lr_hs'].to(device)
                    gt = batch['gt'].to(device)
                    pred = model(pan, ms, hs).clamp(0, 1)
                    for b in range(pred.size(0)):
                        m = all_metrics(pred[b].cpu().numpy(), gt[b].cpu().numpy(),
                                        ratio=cfg['data']['scale_hs'])
                        for k, v in m.items():
                            agg[k].append(v)
            mval = {k: float(np.mean(v)) for k, v in agg.items()}
            print(f'  [{name}] ep {ep:3d}  ' +
                  '  '.join(f'{k}={v:.3f}' for k, v in mval.items()))
            if mval['PSNR'] > best:
                best = mval['PSNR']
                best_metrics = mval
    return best_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--dry_run', action='store_true')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--out', default='results/compare.csv')
    args = ap.parse_args()

    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[env] device={device}')

    # 数据
    if args.dry_run:
        ds_train = RandomFusionDataset(num_samples=16, hs_bands=cfg['data']['hs_bands'],
                                       ms_bands=cfg['data']['ms_bands'])
        ds_val = RandomFusionDataset(num_samples=4, seed=1,
                                     hs_bands=cfg['data']['hs_bands'],
                                     ms_bands=cfg['data']['ms_bands'])
    else:
        ds_train = FusionDataset(cfg['data']['root'], 'train')
        ds_val = FusionDataset(cfg['data']['root'], 'val')
    tl = DataLoader(ds_train, batch_size=cfg['data']['batch_size'],
                    shuffle=True, drop_last=True)
    vl = DataLoader(ds_val, batch_size=1, shuffle=False)

    rows = []
    for name, ctor in MODEL_ZOO.items():
        print(f'=== training {name} ===')
        torch.manual_seed(cfg['experiment']['seed'])
        model = ctor(cfg)
        m = train_and_eval(name, model, tl, vl, cfg, device, args.epochs)
        params = sum(p.numel() for p in model.parameters())
        rows.append({'method': name, 'params_M': round(params / 1e6, 3), **m})

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['method', 'params_M', 'PSNR', 'SSIM',
                                          'SAM', 'ERGAS', 'CC'])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print('=' * 60)
    print(f'{"Method":<15s}{"Params(M)":>10s}{"PSNR":>10s}{"SSIM":>10s}'
          f'{"SAM":>10s}{"ERGAS":>10s}{"CC":>10s}')
    for r in rows:
        print(f'{r["method"]:<15s}{r["params_M"]:>10.3f}'
              f'{r["PSNR"]:>10.3f}{r["SSIM"]:>10.3f}'
              f'{r["SAM"]:>10.3f}{r["ERGAS"]:>10.3f}{r["CC"]:>10.3f}')
    print(f'[done] CSV → {out_path}')


if __name__ == '__main__':
    main()
