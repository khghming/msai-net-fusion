"""
MSST-Net 简化复现（Jia et al., Information Fusion 2023）。

核心思想：两支路网络 + 谱 Transformer（SpeT） + 空 Transformer（SpaT）。
本版去掉自监督预训练分支，保留主干推理结构。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..modules import WindowSelfAttention


class SpatialTransformerLayer(nn.Module):
    def __init__(self, dim, heads=8, window=8):
        super().__init__()
        self.norm = nn.GroupNorm(1, dim)
        self.attn = WindowSelfAttention(dim, heads, window)
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, dim * 2, 1), nn.GELU(), nn.Conv2d(dim * 2, dim, 1)
        )

    def forward(self, x):
        x = x + self.attn(self.norm(x))
        x = x + self.ffn(self.norm(x))
        return x


class SpectralAttention(nn.Module):
    """沿光谱维做自注意力（把波段当序列）。"""

    def __init__(self, channels, heads=4):
        super().__init__()
        self.heads = heads
        self.q = nn.Conv2d(channels, channels, 1)
        self.k = nn.Conv2d(channels, channels, 1)
        self.v = nn.Conv2d(channels, channels, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        q = self.q(x).view(B, self.heads, C // self.heads, H * W)
        k = self.k(x).view(B, self.heads, C // self.heads, H * W)
        v = self.v(x).view(B, self.heads, C // self.heads, H * W)
        attn = torch.einsum('bhcn,bhdn->bhcd', q, k) / (H * W) ** 0.5
        attn = attn.softmax(dim=-1)
        out = torch.einsum('bhcd,bhdn->bhcn', attn, v)
        out = out.reshape(B, C, H, W)
        return self.proj(out) + x


class MSSTNetSimple(nn.Module):
    def __init__(self, pan_channels=1, ms_channels=4, hs_channels=31,
                 base=64, num_layers=2, **_):
        super().__init__()
        self.hs_channels = hs_channels
        in_c = pan_channels + ms_channels + hs_channels
        self.stem = nn.Conv2d(in_c, base, 3, padding=1)
        self.spa = nn.ModuleList([SpatialTransformerLayer(base) for _ in range(num_layers)])
        self.spe = nn.ModuleList([SpectralAttention(base) for _ in range(num_layers)])
        self.out = nn.Conv2d(base, hs_channels, 3, padding=1)

    def forward(self, pan, ms, hs):
        target = pan.shape[-2:]
        ms_u = F.interpolate(ms, size=target, mode='bilinear', align_corners=False)
        hs_u = F.interpolate(hs, size=target, mode='bilinear', align_corners=False)
        x = self.stem(torch.cat([pan, ms_u, hs_u], dim=1))
        for spa, spe in zip(self.spa, self.spe):
            x = spa(x)
            x = spe(x)
        return hs_u + self.out(x)


if __name__ == '__main__':
    m = MSSTNetSimple(hs_channels=31, ms_channels=4)
    pan = torch.randn(1, 1, 64, 64); ms = torch.randn(1, 4, 32, 32)
    hs = torch.randn(1, 31, 16, 16)
    print('MSST-simple out:', m(pan, ms, hs).shape,
          'params=', sum(p.numel() for p in m.parameters()) / 1e6, 'M')
