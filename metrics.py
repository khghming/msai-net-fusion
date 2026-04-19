"""
高光谱融合常用评估指标。

全部函数接受 numpy.ndarray，形状 (C, H, W)，数值范围 [0, 1]。
返回标量（float）。
"""
from __future__ import annotations

import numpy as np
from skimage.metrics import structural_similarity as ssim_fn


def psnr(pred: np.ndarray, gt: np.ndarray, max_val: float = 1.0) -> float:
    """峰值信噪比，按波段平均。"""
    mse = np.mean((pred.astype(np.float64) - gt.astype(np.float64)) ** 2, axis=(1, 2))
    mse = np.maximum(mse, 1e-12)
    return float(np.mean(10.0 * np.log10((max_val ** 2) / mse)))


def ssim(pred: np.ndarray, gt: np.ndarray, data_range: float = 1.0) -> float:
    """按波段平均的 SSIM。"""
    vals = []
    for i in range(pred.shape[0]):
        vals.append(ssim_fn(gt[i], pred[i], data_range=data_range))
    return float(np.mean(vals))


def sam(pred: np.ndarray, gt: np.ndarray) -> float:
    """光谱角映射（度）。越小越好，理想 0。"""
    pred = pred.astype(np.float64)
    gt = gt.astype(np.float64)
    dot = np.sum(pred * gt, axis=0)
    n1 = np.linalg.norm(pred, axis=0)
    n2 = np.linalg.norm(gt, axis=0)
    cos = dot / np.maximum(n1 * n2, 1e-12)
    cos = np.clip(cos, -1.0, 1.0)
    angle = np.arccos(cos)           # 弧度
    return float(np.rad2deg(np.mean(angle)))


def ergas(pred: np.ndarray, gt: np.ndarray, ratio: int = 4) -> float:
    """Relative dimensionless global error。越小越好。

    ratio 是 HR / LR 的分辨率比。
    """
    pred = pred.astype(np.float64)
    gt = gt.astype(np.float64)
    C = gt.shape[0]
    rmses = np.sqrt(np.mean((pred - gt) ** 2, axis=(1, 2)))
    means = np.mean(gt, axis=(1, 2))
    means = np.maximum(means, 1e-12)
    val = 100.0 / ratio * np.sqrt(np.mean((rmses / means) ** 2))
    return float(val)


def cc(pred: np.ndarray, gt: np.ndarray) -> float:
    """按波段平均的皮尔逊相关系数。"""
    pred = pred.astype(np.float64)
    gt = gt.astype(np.float64)
    vals = []
    for i in range(pred.shape[0]):
        p = pred[i].flatten()
        g = gt[i].flatten()
        p = p - p.mean()
        g = g - g.mean()
        num = np.sum(p * g)
        den = np.sqrt(np.sum(p ** 2) * np.sum(g ** 2)) + 1e-12
        vals.append(num / den)
    return float(np.mean(vals))


def all_metrics(pred: np.ndarray, gt: np.ndarray, ratio: int = 4) -> dict:
    """一次性算齐所有指标。"""
    return {
        'PSNR': psnr(pred, gt),
        'SSIM': ssim(pred, gt),
        'SAM': sam(pred, gt),
        'ERGAS': ergas(pred, gt, ratio=ratio),
        'CC': cc(pred, gt),
    }


if __name__ == '__main__':
    # 自测：对完全相同的输入，PSNR→inf、SSIM→1、SAM→0、ERGAS→0、CC→1
    gt = np.random.rand(31, 64, 64).astype(np.float32)
    noise = gt + np.random.normal(0, 0.01, gt.shape)
    m = all_metrics(noise, gt, ratio=4)
    for k, v in m.items():
        print(f'{k:6s}: {v:.4f}')
