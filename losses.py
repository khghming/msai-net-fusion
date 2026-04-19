"""
融合模型损失函数：L1 + SAM + SSIM 混合。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gaussian_kernel(window_size: int, sigma: float, channels: int, device, dtype):
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kernel_2d = g.unsqueeze(0) * g.unsqueeze(1)
    kernel = kernel_2d.expand(channels, 1, window_size, window_size).contiguous()
    return kernel


def ssim_loss(pred: torch.Tensor, gt: torch.Tensor, window_size: int = 11,
              data_range: float = 1.0) -> torch.Tensor:
    """按波段独立 SSIM，取 1 − 平均。"""
    C = pred.shape[1]
    kernel = _gaussian_kernel(window_size, 1.5, C, pred.device, pred.dtype)
    mu1 = F.conv2d(pred, kernel, padding=window_size // 2, groups=C)
    mu2 = F.conv2d(gt, kernel, padding=window_size // 2, groups=C)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu12 = mu1 * mu2
    sigma1_sq = F.conv2d(pred * pred, kernel, padding=window_size // 2, groups=C) - mu1_sq
    sigma2_sq = F.conv2d(gt * gt, kernel, padding=window_size // 2, groups=C) - mu2_sq
    sigma12 = F.conv2d(pred * gt, kernel, padding=window_size // 2, groups=C) - mu12
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    ssim_map = ((2 * mu12 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return 1.0 - ssim_map.mean()


def sam_loss(pred: torch.Tensor, gt: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """光谱角损失：用 (1 − cos) 的平滑代理，避免 acos 梯度奇异。"""
    dot = (pred * gt).sum(dim=1)
    n1 = pred.norm(dim=1).clamp(min=eps)
    n2 = gt.norm(dim=1).clamp(min=eps)
    cos = (dot / (n1 * n2)).clamp(-1.0 + eps, 1.0 - eps)
    return (1.0 - cos).mean()


class HybridLoss(nn.Module):
    """总损失 = w1*L1 + w2*SAM + w3*(1-SSIM)。"""

    def __init__(self, l1_weight: float = 1.0, sam_weight: float = 0.1,
                 ssim_weight: float = 0.2):
        super().__init__()
        self.l1_w = l1_weight
        self.sam_w = sam_weight
        self.ssim_w = ssim_weight

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> tuple[torch.Tensor, dict]:
        l_l1 = F.l1_loss(pred, gt)
        l_sam = sam_loss(pred, gt)
        l_ssim = ssim_loss(pred, gt)
        total = self.l1_w * l_l1 + self.sam_w * l_sam + self.ssim_w * l_ssim
        return total, {'L1': l_l1.item(), 'SAM': l_sam.item(), 'SSIM_loss': l_ssim.item()}


if __name__ == '__main__':
    pred = torch.rand(2, 31, 32, 32)
    gt = torch.rand(2, 31, 32, 32)
    crit = HybridLoss()
    loss, parts = crit(pred, gt)
    print(f'total={loss.item():.4f}  parts={parts}')
