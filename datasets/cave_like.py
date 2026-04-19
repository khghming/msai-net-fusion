"""
加载 synthetic.py 预处理好的 HDF5 数据。
"""
from __future__ import annotations

import glob
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class FusionDataset(Dataset):
    """读取 data/CAVE_processed/<split>/*.h5 下的所有 patch。"""

    def __init__(self, root: str | Path, split: str = 'train'):
        self.root = Path(root) / split
        self.files = sorted(glob.glob(str(self.root / '*.h5')))
        if not self.files:
            raise RuntimeError(f'在 {self.root} 下没有找到 .h5 文件。先跑 datasets/synthetic.py')

        # 建立扁平索引：(file_idx, patch_idx)
        self.index = []
        for fi, fp in enumerate(self.files):
            with h5py.File(fp, 'r') as f:
                n = f['gt'].shape[0]
            for pi in range(n):
                self.index.append((fi, pi))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        fi, pi = self.index[i]
        with h5py.File(self.files[fi], 'r') as f:
            return {
                'pan': torch.from_numpy(np.array(f['pan'][pi])).float(),
                'ms': torch.from_numpy(np.array(f['ms'][pi])).float(),
                'lr_hs': torch.from_numpy(np.array(f['lr_hs'][pi])).float(),
                'gt': torch.from_numpy(np.array(f['gt'][pi])).float(),
            }


def build_dataset(cfg: dict, split: str = 'train') -> DataLoader:
    ds = FusionDataset(cfg['data']['root'], split=split)
    return DataLoader(
        ds,
        batch_size=cfg['data']['batch_size'] if split == 'train' else 1,
        shuffle=(split == 'train'),
        num_workers=cfg['data'].get('num_workers', 0),
        pin_memory=True,
        drop_last=(split == 'train'),
    )


class RandomFusionDataset(Dataset):
    """没有真实数据时用的占位：每次返回一组随机张量。用于验证代码能跑通。"""

    def __init__(self, num_samples: int = 64, patch_hs: int = 16,
                 scale_ms: int = 2, scale_hs: int = 4,
                 hs_bands: int = 31, ms_bands: int = 4, seed: int = 0):
        self.n = num_samples
        self.patch_hs = patch_hs
        self.patch_hr = patch_hs * scale_hs
        self.patch_ms = self.patch_hr // scale_ms
        self.hs_bands = hs_bands
        self.ms_bands = ms_bands
        rng = np.random.default_rng(seed)
        self.cache = []
        for _ in range(num_samples):
            gt = rng.random((hs_bands, self.patch_hr, self.patch_hr)).astype(np.float32)
            pan = gt.mean(axis=0, keepdims=True)
            ms_hr = gt[:ms_bands]     # 简化：取前 ms_bands
            ms = ms_hr[:, ::scale_ms, ::scale_ms]
            lr_hs = gt[:, ::scale_hs, ::scale_hs]
            self.cache.append({'pan': pan, 'ms': ms, 'lr_hs': lr_hs, 'gt': gt})

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        d = self.cache[i]
        return {k: torch.from_numpy(v).float() for k, v in d.items()}


if __name__ == '__main__':
    ds = RandomFusionDataset(num_samples=4)
    for k, v in ds[0].items():
        print(f'{k:6s}: {tuple(v.shape)}  min={v.min():.3f}  max={v.max():.3f}')
