"""
训练主脚本。

用法:
    python train.py --config configs/default.yaml
    python train.py --config configs/default.yaml --dry_run   # 用随机数据冒烟测试
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.cave_like import FusionDataset, RandomFusionDataset
from losses import HybridLoss
from metrics import all_metrics
from models.msai_net import MSAINet


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(cfg: dict) -> nn.Module:
    m = cfg['model']
    return MSAINet(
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
    )


def build_loaders(cfg: dict, dry_run: bool):
    if dry_run:
        ds_train = RandomFusionDataset(
            num_samples=16,
            patch_hs=cfg['data']['patch_size'],
            scale_ms=cfg['data']['scale_ms'],
            scale_hs=cfg['data']['scale_hs'],
            hs_bands=cfg['data']['hs_bands'],
            ms_bands=cfg['data']['ms_bands'],
        )
        ds_val = RandomFusionDataset(num_samples=4, seed=1,
                                     patch_hs=cfg['data']['patch_size'],
                                     scale_ms=cfg['data']['scale_ms'],
                                     scale_hs=cfg['data']['scale_hs'],
                                     hs_bands=cfg['data']['hs_bands'],
                                     ms_bands=cfg['data']['ms_bands'])
    else:
        ds_train = FusionDataset(cfg['data']['root'], 'train')
        ds_val = FusionDataset(cfg['data']['root'], 'val')

    tl = DataLoader(ds_train, batch_size=cfg['data']['batch_size'],
                    shuffle=True, num_workers=cfg['data'].get('num_workers', 0),
                    pin_memory=True, drop_last=True)
    vl = DataLoader(ds_val, batch_size=1, shuffle=False,
                    num_workers=0, pin_memory=True)
    return tl, vl


def train_one_epoch(model, loader, criterion, optimizer, scaler, device,
                    grad_clip: float, amp: bool):
    model.train()
    running = {'total': 0.0, 'L1': 0.0, 'SAM': 0.0, 'SSIM_loss': 0.0}
    for batch in loader:
        pan = batch['pan'].to(device, non_blocking=True)
        ms = batch['ms'].to(device, non_blocking=True)
        lr_hs = batch['lr_hs'].to(device, non_blocking=True)
        gt = batch['gt'].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', enabled=amp):
            pred = model(pan, ms, lr_hs)
            loss, parts = criterion(pred, gt)

        if amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        running['total'] += loss.item()
        for k in ('L1', 'SAM', 'SSIM_loss'):
            running[k] += parts[k]

    n = len(loader)
    return {k: v / n for k, v in running.items()}


@torch.no_grad()
def validate(model, loader, device, ratio: int):
    model.eval()
    all_m = {'PSNR': [], 'SSIM': [], 'SAM': [], 'ERGAS': [], 'CC': []}
    for batch in loader:
        pan = batch['pan'].to(device)
        ms = batch['ms'].to(device)
        lr_hs = batch['lr_hs'].to(device)
        gt = batch['gt'].to(device)
        pred = model(pan, ms, lr_hs).clamp(0, 1)
        for b in range(pred.size(0)):
            m = all_metrics(pred[b].cpu().numpy(), gt[b].cpu().numpy(), ratio=ratio)
            for k, v in m.items():
                all_m[k].append(v)
    return {k: float(np.mean(v)) for k, v in all_m.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--dry_run', action='store_true',
                    help='用随机数据做冒烟测试（不依赖真实数据集）')
    ap.add_argument('--epochs', type=int, default=None,
                    help='覆盖 config 中的 epochs（调试用）')
    args = ap.parse_args()

    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    if args.epochs is not None:
        cfg['train']['epochs'] = args.epochs

    set_seed(cfg['experiment']['seed'])

    # 设备
    device = torch.device(cfg.get('device', 'cuda')
                          if torch.cuda.is_available() else 'cpu')
    print(f'[env] device={device}  torch={torch.__version__}')

    # 输出目录
    out_dir = Path(cfg['experiment']['out_dir'])
    out_dir.mkdir(parents=True, exist_ok=True)

    # 数据
    train_loader, val_loader = build_loaders(cfg, args.dry_run)
    print(f'[data] train batches={len(train_loader)}  val samples={len(val_loader)}')

    # 模型
    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'[model] params={n_params/1e6:.2f} M')

    # 损失 / 优化
    criterion = HybridLoss(
        l1_weight=cfg['loss']['l1_weight'],
        sam_weight=cfg['loss']['sam_weight'],
        ssim_weight=cfg['loss']['ssim_weight'],
    ).to(device)
    optimizer = Adam(model.parameters(),
                     lr=cfg['optim']['lr'],
                     weight_decay=cfg['optim'].get('weight_decay', 0.0))
    scheduler = CosineAnnealingLR(optimizer,
                                  T_max=cfg['train']['epochs'],
                                  eta_min=cfg['optim'].get('min_lr', 1e-6))
    scaler = torch.amp.GradScaler('cuda', enabled=cfg['train'].get('amp', True))

    best_psnr = 0.0
    log_path = out_dir / 'train.log'
    log_f = open(log_path, 'w', encoding='utf-8')

    for epoch in range(1, cfg['train']['epochs'] + 1):
        tr = train_one_epoch(model, train_loader, criterion, optimizer, scaler,
                             device, cfg['train'].get('grad_clip', 1.0),
                             cfg['train'].get('amp', True))
        scheduler.step()

        line = (f'epoch {epoch:3d}  lr={optimizer.param_groups[0]["lr"]:.2e}  '
                f'loss={tr["total"]:.4f} (L1={tr["L1"]:.4f} '
                f'SAM={tr["SAM"]:.4f} SSIM_loss={tr["SSIM_loss"]:.4f})')
        print(line)
        log_f.write(line + '\n')

        if epoch % cfg['train'].get('val_every', 5) == 0:
            val_m = validate(model, val_loader, device,
                             ratio=cfg['data']['scale_hs'])
            vline = '  [val] ' + '  '.join(f'{k}={v:.4f}' for k, v in val_m.items())
            print(vline)
            log_f.write(vline + '\n')
            log_f.flush()

            if val_m['PSNR'] > best_psnr:
                best_psnr = val_m['PSNR']
                torch.save({'epoch': epoch, 'state_dict': model.state_dict(),
                            'cfg': cfg, 'metrics': val_m}, out_dir / 'best.pth')
                print(f'  ↑ new best PSNR={best_psnr:.4f}, saved best.pth')

        if epoch % cfg['train'].get('save_every', 50) == 0:
            torch.save({'epoch': epoch, 'state_dict': model.state_dict(),
                        'cfg': cfg}, out_dir / f'epoch_{epoch:03d}.pth')

    # 最终
    torch.save({'epoch': cfg['train']['epochs'], 'state_dict': model.state_dict(),
                'cfg': cfg}, out_dir / 'last.pth')
    log_f.close()
    print(f'[done] best PSNR={best_psnr:.4f}  logs → {log_path}')


if __name__ == '__main__':
    main()
