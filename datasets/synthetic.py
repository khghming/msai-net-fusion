"""
按 Wald 协议从 HR HS 合成 PAN / MS / LR-HS 三元组。

Wald 协议（Wald et al., 2000）：
    - 真值 GT = 原始 HR HS
    - 输入 LR-HS = HR HS → 高斯低通 → 降采样 r2 倍
    - 输入 MR-MS = HR HS 按光谱响应函数 SRF 投到 MS 波段 → 低通 → 降采样 r1 倍
    - 输入 HR-PAN = HR HS 在可见光波段加权平均

用法：
    python datasets/synthetic.py --src data/CAVE --out data/CAVE_processed \
           --scale_ms 2 --scale_hs 4 --ms_bands 4 --patch_size 64 --stride 32
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
import h5py


# --- CAVE 数据集：每个场景是 31 个 TIF 波段，400-700nm @ 10nm 间隔 ---
# SRF 近似值（R, G, B, NIR 仿 Landsat 8 粗略匹配）
# CAVE 波段索引 0-30 对应 400, 410, …, 700 nm
def default_ms_srf(num_hs_bands: int = 31, num_ms_bands: int = 4) -> np.ndarray:
    """生成模拟 MS 光谱响应函数 (num_ms_bands, num_hs_bands)。

    每行是一条 MS 波段对全部 HS 波段的加权系数，权重 ≥ 0，且每行和归一化。
    """
    srf = np.zeros((num_ms_bands, num_hs_bands), dtype=np.float32)
    # 把 HS 波段按波长范围粗分为 num_ms_bands 段（近似蓝绿红 NIR）
    edges = np.linspace(0, num_hs_bands, num_ms_bands + 1, dtype=int)
    for b in range(num_ms_bands):
        lo, hi = edges[b], edges[b + 1]
        # 高斯型，中心在段中间
        center = (lo + hi) / 2 - 0.5
        sigma = max((hi - lo) / 3.0, 1.0)
        idx = np.arange(num_hs_bands, dtype=np.float32)
        w = np.exp(-((idx - center) ** 2) / (2 * sigma ** 2))
        w[:lo] *= 0.1          # 主带外弱响应
        w[hi:] *= 0.1
        srf[b] = w / w.sum()
    return srf


def default_pan_srf(num_hs_bands: int = 31) -> np.ndarray:
    """PAN 响应：在可见光范围内加权平均。"""
    srf = np.zeros(num_hs_bands, dtype=np.float32)
    # 前 ~21 个波段（400-600nm），加权
    limit = int(num_hs_bands * 0.7)
    srf[:limit] = 1.0 / limit
    return srf


def gaussian_downsample(x: np.ndarray, scale: int, sigma: float | None = None) -> np.ndarray:
    """先高斯低通再按 stride 降采样。x: (C, H, W)。"""
    if sigma is None:
        sigma = scale / 2.355   # FWHM ~= scale
    blurred = np.empty_like(x)
    for c in range(x.shape[0]):
        blurred[c] = gaussian_filter(x[c], sigma=sigma)
    return blurred[:, ::scale, ::scale]


def synthesize(hr_hs: np.ndarray, scale_ms: int = 2, scale_hs: int = 4,
               num_ms_bands: int = 4) -> dict:
    """
    输入:
        hr_hs: (Chs, H, W)  归一化到 [0,1] 的 HR HS
    输出:
        dict(
            gt   = hr_hs,
            pan  = (1,  H,        W       ),
            ms   = (Cms, H/r_ms,  W/r_ms  ),
            lr_hs= (Chs, H/r_hs,  W/r_hs  ),
        )
    """
    Chs, H, W = hr_hs.shape
    assert H % scale_hs == 0 and W % scale_hs == 0, \
        f"H,W 必须能被 scale_hs={scale_hs} 整除，得到 {H},{W}"

    # PAN：光谱加权平均 → (1, H, W)
    pan_srf = default_pan_srf(Chs)[:, None, None]        # (Chs,1,1)
    pan = (hr_hs * pan_srf).sum(axis=0, keepdims=True)   # (1,H,W)

    # MS：SRF 投影到 Cms 波段，再高斯降采样
    ms_srf = default_ms_srf(Chs, num_ms_bands)           # (Cms, Chs)
    ms_hr = np.einsum('bc,chw->bhw', ms_srf, hr_hs)      # (Cms, H, W)
    ms = gaussian_downsample(ms_hr, scale_ms)

    # LR-HS：高斯降采样
    lr_hs = gaussian_downsample(hr_hs, scale_hs)

    return {'gt': hr_hs.astype(np.float32),
            'pan': pan.astype(np.float32),
            'ms': ms.astype(np.float32),
            'lr_hs': lr_hs.astype(np.float32)}


def load_cave_scene(scene_dir: Path, num_bands: int = 31) -> np.ndarray:
    """CAVE 每个场景是 31 个 png 波段图。

    CAVE 官方包结构嵌套：<scene>_ms/<scene>_ms/<scene>_ms_NN.png
    仅认波段图 `*_ms_NN.png`，跳过 RGB 预览 / Thumbs.db。
    """
    import re
    from PIL import Image
    # 向下找第一个真正含 _ms_NN.png 的目录
    candidate_dirs = [scene_dir]
    for sub in scene_dir.iterdir():
        if sub.is_dir():
            candidate_dirs.append(sub)
    band_files = []
    for d in candidate_dirs:
        matched = sorted([f for f in d.iterdir()
                          if re.match(r'.*_ms_\d{2}\.png$', f.name, re.IGNORECASE)])
        if len(matched) >= num_bands:
            band_files = matched
            break
    if len(band_files) < num_bands:
        raise RuntimeError(f'{scene_dir}: 找到 {len(band_files)} 个波段图, 期望 {num_bands}')
    imgs = []
    for f in band_files[:num_bands]:
        im = np.array(Image.open(f), dtype=np.float32)
        if im.ndim == 3:      # 意外的 RGB
            im = im.mean(axis=-1)
        im = im / 65535.0 if im.max() > 256 else im / 255.0
        imgs.append(im)
    hr = np.stack(imgs, axis=0)                 # (C, H, W)
    # CAVE 原始 512x512；做中心裁剪到能被 scale_hs*scale_ms*patch_stride 整除的尺寸
    return hr


def extract_patches(data: dict, patch_size_hs: int, stride_hs: int,
                    scale_hs: int, scale_ms: int) -> list[dict]:
    """按 HR 大小切块，同时保证 LR 块对齐。输出 list[dict]。"""
    gt = data['gt']
    _, H, W = gt.shape
    phs = patch_size_hs * scale_hs          # HR patch size
    pms = patch_size_hs * scale_hs // scale_ms
    stride = stride_hs * scale_hs
    patches = []
    for i in range(0, H - phs + 1, stride):
        for j in range(0, W - phs + 1, stride):
            i_ms, j_ms = i // scale_ms, j // scale_ms
            i_hs, j_hs = i // scale_hs, j // scale_hs
            patches.append({
                'gt': gt[:, i:i + phs, j:j + phs],
                'pan': data['pan'][:, i:i + phs, j:j + phs],
                'ms': data['ms'][:, i_ms:i_ms + pms, j_ms:j_ms + pms],
                'lr_hs': data['lr_hs'][:, i_hs:i_hs + patch_size_hs,
                                       j_hs:j_hs + patch_size_hs],
            })
    return patches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True, help='CAVE 根目录（含若干场景子目录）')
    ap.add_argument('--out', required=True, help='输出 HDF5 根目录')
    ap.add_argument('--scale_ms', type=int, default=2)
    ap.add_argument('--scale_hs', type=int, default=4)
    ap.add_argument('--ms_bands', type=int, default=4)
    ap.add_argument('--patch_size', type=int, default=16,
                    help='LR-HS patch size（HR 会是此值 × scale_hs）')
    ap.add_argument('--stride', type=int, default=8)
    ap.add_argument('--val_ratio', type=float, default=0.1)
    ap.add_argument('--test_ratio', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    scenes = sorted([p for p in src.iterdir() if p.is_dir()])
    if not scenes:
        raise RuntimeError(f'{src} 下没有场景子目录')

    rng = np.random.default_rng(args.seed)
    rng.shuffle(scenes)
    n = len(scenes)
    n_test = max(1, int(n * args.test_ratio))
    n_val = max(1, int(n * args.val_ratio))
    split = {
        'test': scenes[:n_test],
        'val': scenes[n_test:n_test + n_val],
        'train': scenes[n_test + n_val:],
    }

    for sp, sp_scenes in split.items():
        sp_dir = out / sp
        sp_dir.mkdir(exist_ok=True)
        print(f'[{sp}] {len(sp_scenes)} 场景')
        for sc in sp_scenes:
            try:
                hr = load_cave_scene(sc, num_bands=31)
            except Exception as e:
                print(f'  skip {sc.name}: {e}')
                continue
            data = synthesize(hr, args.scale_ms, args.scale_hs, args.ms_bands)
            if sp == 'train':
                patches = extract_patches(data, args.patch_size, args.stride,
                                          args.scale_hs, args.scale_ms)
                with h5py.File(sp_dir / f'{sc.name}.h5', 'w') as f:
                    for k in ['gt', 'pan', 'ms', 'lr_hs']:
                        f.create_dataset(k, data=np.stack([p[k] for p in patches]))
                print(f'  {sc.name}: {len(patches)} patches')
            else:
                # 整张图保存
                with h5py.File(sp_dir / f'{sc.name}.h5', 'w') as f:
                    for k in ['gt', 'pan', 'ms', 'lr_hs']:
                        f.create_dataset(k, data=data[k][None])   # 加 batch 维
                print(f'  {sc.name}: full image saved')


if __name__ == '__main__':
    main()
