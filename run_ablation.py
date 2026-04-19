"""
消融实验一键脚本：训练 full + 4 个消融版本 + 输出对比表。

用法:
    python run_ablation.py --epochs 200 --out results/ablation.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from datasets.cave_like import FusionDataset, RandomFusionDataset
from losses import HybridLoss
from metrics import all_metrics
from models.msai_net import MSAINet


VARIANTS = {
    'Full':           dict(use_multiscale=True,  use_transformer=True,
                           use_cbam=True, use_freqdecomp=True),
    'w/o MultiScale': dict(use_multiscale=False, use_transformer=True,
                           use_cbam=True, use_freqdecomp=True),
    'w/o Transformer':dict(use_multiscale=True,  use_transformer=False,
                           use_cbam=True, use_freqdecomp=True),
    'w/o CBAM':       dict(use_multiscale=True,  use_transformer=True,
                           use_cbam=False, use_freqdecomp=True),
    'w/o FreqDecomp': dict(use_multiscale=True,  use_transformer=True,
                           use_cbam=True, use_freqdecomp=False),
}


def train_and_eval(name, model, tl, vl, cfg, device, epochs):
    model = model.to(device)
    criterion = HybridLoss(**cfg['loss']).to(device)
    opt = Adam(model.parameters(), lr=cfg['optim']['lr'])
    sch = CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    best = 0.0; best_m = None
    for ep in range(1, epochs + 1):
        model.train()
        for batch in tl:
            pan = batch['pan'].to(device); ms = batch['ms'].to(device)
            hs = batch['lr_hs'].to(device); gt = batch['gt'].to(device)
            opt.zero_grad()
            loss, _ = criterion(model(pan, ms, hs), gt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sch.step()
        if ep % 5 == 0 or ep == epochs:
            model.eval()
            agg = {'PSNR': [], 'SSIM': [], 'SAM': [], 'ERGAS': [], 'CC': []}
            with torch.no_grad():
                for batch in vl:
                    pan = batch['pan'].to(device); ms = batch['ms'].to(device)
                    hs = batch['lr_hs'].to(device); gt = batch['gt'].to(device)
                    pred = model(pan, ms, hs).clamp(0, 1)
                    for b in range(pred.size(0)):
                        m = all_metrics(pred[b].cpu().numpy(), gt[b].cpu().numpy(),
                                        ratio=cfg['data']['scale_hs'])
                        for k, v in m.items():
                            agg[k].append(v)
            mv = {k: float(np.mean(v)) for k, v in agg.items()}
            print(f'  [{name}] ep {ep:3d}  ' +
                  '  '.join(f'{k}={v:.3f}' for k, v in mv.items()))
            if mv['PSNR'] > best:
                best = mv['PSNR']; best_m = mv
    return best_m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/default.yaml')
    ap.add_argument('--dry_run', action='store_true')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--out', default='results/ablation.csv')
    args = ap.parse_args()

    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if args.dry_run:
        ds_train = RandomFusionDataset(num_samples=16,
                                       hs_bands=cfg['data']['hs_bands'],
                                       ms_bands=cfg['data']['ms_bands'])
        ds_val = RandomFusionDataset(num_samples=4, seed=1,
                                     hs_bands=cfg['data']['hs_bands'],
                                     ms_bands=cfg['data']['ms_bands'])
    else:
        ds_train = FusionDataset(cfg['data']['root'], 'train')
        ds_val = FusionDataset(cfg['data']['root'], 'val')
    tl = DataLoader(ds_train, batch_size=cfg['data']['batch_size'],
                    shuffle=True, drop_last=True)
    vl = DataLoader(ds_val, batch_size=1)

    rows = []
    for name, flags in VARIANTS.items():
        print(f'=== {name} ===')
        torch.manual_seed(cfg['experiment']['seed'])
        model = MSAINet(pan_channels=1,
                        ms_channels=cfg['data']['ms_bands'],
                        hs_channels=cfg['data']['hs_bands'],
                        **flags)
        m = train_and_eval(name, model, tl, vl, cfg, device, args.epochs)
        params = sum(p.numel() for p in model.parameters())
        rows.append({'variant': name, 'params_M': round(params / 1e6, 3), **m})

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['variant', 'params_M', 'PSNR', 'SSIM',
                                          'SAM', 'ERGAS', 'CC'])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f'[done] CSV → {args.out}')


if __name__ == '__main__':
    main()
