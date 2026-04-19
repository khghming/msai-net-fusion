"""
MSAI-Net: Multi-Scale Attention Integrated Network

端到端 PAN-MS-HS 三模态集成融合网络。
输入:
  - PAN: (B, 1,   H,    W   )  HR 全色
  - MS:  (B, Cms, H/r1, W/r1)  MR 多光谱
  - HS:  (B, Chs, H/r2, W/r2)  LR 高光谱
输出:
  - HR-HS: (B, Chs, H, W)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import (
    ResBlock,
    CBAM,
    MultiScaleBlock,
    TransformerBlock,
    FreqDecompBlock,
)


class BranchEncoder(nn.Module):
    """单模态编码器：先上采样到目标分辨率，再卷积提特征。"""

    def __init__(self, in_channels: int, out_channels: int, num_resblocks: int = 2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(*[ResBlock(out_channels) for _ in range(num_resblocks)])

    def forward(self, x, target_hw=None):
        if target_hw is not None and (x.shape[-2:] != target_hw):
            x = F.interpolate(x, size=target_hw, mode='bilinear', align_corners=False)
        x = self.stem(x)
        x = self.blocks(x)
        return x


class FusionTrunk(nn.Module):
    """并行的多尺度 + Transformer + 频率分解三支路融合。"""

    def __init__(self, channels: int, num_heads: int = 8,
                 use_multiscale: bool = True,
                 use_transformer: bool = True,
                 use_freqdecomp: bool = True,
                 use_cbam: bool = True):
        super().__init__()
        self.use_multiscale = use_multiscale
        self.use_transformer = use_transformer
        self.use_freqdecomp = use_freqdecomp

        branches = 0
        if use_multiscale:
            self.ms_block = MultiScaleBlock(channels)
            branches += 1
        if use_transformer:
            self.trans_block = TransformerBlock(channels, num_heads=num_heads, window_size=8)
            branches += 1
        if use_freqdecomp:
            self.freq_block = FreqDecompBlock(channels)
            branches += 1
        if branches == 0:
            raise ValueError("至少启用一个融合支路")

        self.fuse = nn.Sequential(
            nn.Conv2d(channels * branches, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.cbam = CBAM(channels) if use_cbam else nn.Identity()

    def forward(self, x):
        outs = []
        if self.use_multiscale:
            outs.append(self.ms_block(x))
        if self.use_transformer:
            outs.append(self.trans_block(x))
        if self.use_freqdecomp:
            outs.append(self.freq_block(x))
        y = self.fuse(torch.cat(outs, dim=1))
        y = self.cbam(y)
        return y + x


class Decoder(nn.Module):
    """轻量解码器：若干 ResBlock + 1x1 输出光谱通道。"""

    def __init__(self, in_channels: int, out_channels: int, num_resblocks: int = 2):
        super().__init__()
        self.blocks = nn.Sequential(*[ResBlock(in_channels) for _ in range(num_resblocks)])
        self.out = nn.Conv2d(in_channels, out_channels, 3, padding=1)

    def forward(self, x):
        x = self.blocks(x)
        return self.out(x)


class MSAINet(nn.Module):
    """主网络。"""

    def __init__(self,
                 pan_channels: int = 1,
                 ms_channels: int = 4,
                 hs_channels: int = 31,
                 base_channels: int = 64,
                 fusion_channels: int = 128,
                 num_resblocks: int = 2,
                 num_heads: int = 8,
                 use_multiscale: bool = True,
                 use_transformer: bool = True,
                 use_freqdecomp: bool = True,
                 use_cbam: bool = True,
                 **_):
        super().__init__()
        self.hs_channels = hs_channels

        self.pan_enc = BranchEncoder(pan_channels, base_channels, num_resblocks)
        self.ms_enc = BranchEncoder(ms_channels, base_channels, num_resblocks)
        self.hs_enc = BranchEncoder(hs_channels, base_channels, num_resblocks)

        # 1x1 Conv 把 3 支路拼接（3*base）投到 fusion_channels
        self.fuse_in = nn.Sequential(
            nn.Conv2d(base_channels * 3, fusion_channels, 1, bias=False),
            nn.BatchNorm2d(fusion_channels),
            nn.ReLU(inplace=True),
        )

        self.trunk = FusionTrunk(
            channels=fusion_channels,
            num_heads=num_heads,
            use_multiscale=use_multiscale,
            use_transformer=use_transformer,
            use_freqdecomp=use_freqdecomp,
            use_cbam=use_cbam,
        )

        # 全局残差（长跳）：直接把 HS 上采样到 HR 再残差
        self.global_up = nn.Identity()  # 上采样在 forward 里做

        self.decoder = Decoder(fusion_channels, hs_channels, num_resblocks)

    def forward(self, pan, ms, hs):
        # pan: (B,1,H,W) ;  ms: (B,Cms,H/r1,W/r1) ;  hs: (B,Chs,H/r2,W/r2)
        target_hw = pan.shape[-2:]

        # 1) 三支路编码（统一到目标分辨率）
        f_pan = self.pan_enc(pan, target_hw)
        f_ms = self.ms_enc(ms, target_hw)
        f_hs = self.hs_enc(hs, target_hw)

        # 2) 通道拼接并投影
        f = self.fuse_in(torch.cat([f_pan, f_ms, f_hs], dim=1))

        # 3) 多分支融合主干
        f = self.trunk(f)

        # 4) 解码 + 长跳残差（HS 上采样作为光谱基线）
        res = self.decoder(f)
        hs_up = F.interpolate(hs, size=target_hw, mode='bilinear', align_corners=False)
        return hs_up + res


if __name__ == '__main__':
    # 自测
    net = MSAINet(pan_channels=1, ms_channels=4, hs_channels=31,
                  base_channels=64, fusion_channels=128)
    pan = torch.randn(1, 1, 64, 64)
    ms = torch.randn(1, 4, 32, 32)
    hs = torch.randn(1, 31, 16, 16)
    out = net(pan, ms, hs)
    params = sum(p.numel() for p in net.parameters())
    print(f'Input:  pan={tuple(pan.shape)}  ms={tuple(ms.shape)}  hs={tuple(hs.shape)}')
    print(f'Output: {tuple(out.shape)}')
    print(f'Params: {params/1e6:.2f} M')
