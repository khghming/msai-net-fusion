"""
Building blocks for MSAI-Net.

Contains:
    ResBlock            —  残差卷积块
    CBAM                —  通道+空间注意力
    MultiScaleBlock     —  并行膨胀卷积的多尺度特征提取
    TransformerBlock    —  基于 MHSA 的局部窗口 Transformer
    FreqDecompBlock     —  高低频分解 + 分支处理 + 重组
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    """两层 3x3 卷积 + 残差连接。"""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + identity)


class ChannelAttention(nn.Module):
    """CBAM 通道注意力：同时使用 AvgPool 和 MaxPool。"""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.shape
        avg = F.adaptive_avg_pool2d(x, 1).view(b, c)
        mx = F.adaptive_max_pool2d(x, 1).view(b, c)
        attn = self.sigmoid(self.mlp(avg) + self.mlp(mx)).view(b, c, 1, 1)
        return x * attn


class SpatialAttention(nn.Module):
    """CBAM 空间注意力：沿通道轴做 AvgPool + MaxPool → 7x7 conv。"""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=pad, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        mx = x.max(dim=1, keepdim=True)[0]
        attn = self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return x * attn


class CBAM(nn.Module):
    """Convolutional Block Attention Module。参考 Woo et al., ECCV 2018。"""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention()

    def forward(self, x):
        x = self.ca(x)
        x = self.sa(x)
        return x


class MultiScaleBlock(nn.Module):
    """并行膨胀卷积的多尺度特征提取。

    四条支路：膨胀率 1 / 2 / 4 + 1x1 → Concat → 1x1 Conv 融合。
    输入输出通道一致，等效"感受野金字塔"。
    """

    def __init__(self, channels: int):
        super().__init__()
        branch_c = channels // 4
        self.b1 = nn.Sequential(nn.Conv2d(channels, branch_c, 3, padding=1, dilation=1, bias=False),
                                nn.BatchNorm2d(branch_c), nn.ReLU(inplace=True))
        self.b2 = nn.Sequential(nn.Conv2d(channels, branch_c, 3, padding=2, dilation=2, bias=False),
                                nn.BatchNorm2d(branch_c), nn.ReLU(inplace=True))
        self.b4 = nn.Sequential(nn.Conv2d(channels, branch_c, 3, padding=4, dilation=4, bias=False),
                                nn.BatchNorm2d(branch_c), nn.ReLU(inplace=True))
        self.b1x1 = nn.Sequential(nn.Conv2d(channels, branch_c, 1, bias=False),
                                  nn.BatchNorm2d(branch_c), nn.ReLU(inplace=True))
        self.fuse = nn.Sequential(
            nn.Conv2d(branch_c * 4, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        y = torch.cat([self.b1(x), self.b2(x), self.b4(x), self.b1x1(x)], dim=1)
        return self.fuse(y) + x


class WindowSelfAttention(nn.Module):
    """基于窗口的多头自注意力（降低显存，适合遥感大图）。

    将 H×W 划为 window×window 的不重叠窗口，窗口内做 MHSA。
    """

    def __init__(self, dim: int, num_heads: int = 8, window_size: int = 8):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.window_size = window_size
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        ws = self.window_size
        # 边界填充
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        Hp, Wp = x.shape[-2:]
        # 展为窗口 (B, nH, nW, ws, ws, C) → (B*nH*nW, ws*ws, C)
        x = x.permute(0, 2, 3, 1).contiguous()                       # B, H, W, C
        x = x.view(B, Hp // ws, ws, Wp // ws, ws, C)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()                 # B, nH, nW, ws, ws, C
        nH, nW = x.shape[1], x.shape[2]
        windows = x.view(B * nH * nW, ws * ws, C)
        # MHSA
        qkv = self.qkv(windows).reshape(-1, ws * ws, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)                             # 3, B*, heads, N, d
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(-1, ws * ws, C)
        out = self.proj(out)
        # 还原
        out = out.view(B, nH, nW, ws, ws, C)
        out = out.permute(0, 1, 3, 2, 4, 5).contiguous()
        out = out.view(B, Hp, Wp, C).permute(0, 3, 1, 2).contiguous()
        if pad_h or pad_w:
            out = out[:, :, :H, :W]
        return out


class TransformerBlock(nn.Module):
    """标准 Pre-Norm Transformer：LN → WinMHSA → LN → FFN。"""

    def __init__(self, dim: int, num_heads: int = 8, window_size: int = 8, mlp_ratio: float = 2.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(1, dim)
        self.attn = WindowSelfAttention(dim, num_heads, window_size)
        self.norm2 = nn.GroupNorm(1, dim)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, dim, 1),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class FreqDecompBlock(nn.Module):
    """高低频分解 + 分支处理 + 重组。

    低频：平均池化后上采样（模拟高斯低通）
    高频：原始 − 低频
    两支路各过 CBAM + 残差卷积，再相加重组。
    """

    def __init__(self, channels: int, pool_size: int = 4):
        super().__init__()
        self.pool_size = pool_size
        self.low_branch = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            CBAM(channels),
        )
        self.high_branch = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            CBAM(channels),
        )
        self.fuse = nn.Conv2d(channels * 2, channels, 1, bias=False)

    def forward(self, x):
        H, W = x.shape[-2:]
        low = F.avg_pool2d(x, kernel_size=self.pool_size, stride=self.pool_size)
        low = F.interpolate(low, size=(H, W), mode='bilinear', align_corners=False)
        high = x - low
        low = self.low_branch(low)
        high = self.high_branch(high)
        return self.fuse(torch.cat([low, high], dim=1)) + x


if __name__ == '__main__':
    # 自测
    x = torch.randn(2, 64, 32, 32)
    for name, mod in [
        ('ResBlock',      ResBlock(64)),
        ('CBAM',          CBAM(64)),
        ('MultiScale',    MultiScaleBlock(64)),
        ('Transformer',   TransformerBlock(64, num_heads=8, window_size=8)),
        ('FreqDecomp',    FreqDecompBlock(64)),
    ]:
        y = mod(x)
        params = sum(p.numel() for p in mod.parameters())
        print(f'{name:15s} in={tuple(x.shape)} out={tuple(y.shape)} params={params/1e3:.1f}K')
