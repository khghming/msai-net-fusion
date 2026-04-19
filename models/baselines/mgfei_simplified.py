"""
MGFEI-Net 简化复现（Meng et al., TGRS 2023）。

仅保留核心思想：
  1) 多尺度分组（multiscale grouping）：把三模态先各自下采样到若干尺度。
  2) 反馈嵌入（feedback embedded）：用 GRU-like 循环让解码器多次利用编码器特征。
  3) 混合尺度集成（hybrid-scale integrated module）：注意力融合。

此实现按本科毕设可读性优先，不追求逐层精确复现原作。对比实验中作为"方法 C"。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class HybridScaleModule(nn.Module):
    """混合尺度 + 注意力融合。"""

    def __init__(self, channels):
        super().__init__()
        self.scale1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.scale2 = nn.Conv2d(channels, channels, 3, padding=1, dilation=1)
        self.scale3 = nn.Conv2d(channels, channels, 3, padding=2, dilation=2)
        self.attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 3, channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels * 3, 1),
            nn.Sigmoid(),
        )
        self.out = nn.Conv2d(channels * 3, channels, 1)

    def forward(self, x):
        y = torch.cat([self.scale1(x), self.scale2(x), self.scale3(x)], dim=1)
        w = self.attn(y)
        return self.out(y * w) + x


class MGFEINetSimple(nn.Module):
    def __init__(self, pan_channels=1, ms_channels=4, hs_channels=31,
                 base=48, feedback_steps=2, **_):
        super().__init__()
        self.hs_channels = hs_channels
        self.feedback_steps = feedback_steps

        self.enc_pan = nn.Sequential(nn.Conv2d(pan_channels, base, 3, padding=1),
                                     nn.ReLU(inplace=True))
        self.enc_ms = nn.Sequential(nn.Conv2d(ms_channels, base, 3, padding=1),
                                    nn.ReLU(inplace=True))
        self.enc_hs = nn.Sequential(nn.Conv2d(hs_channels, base, 3, padding=1),
                                    nn.ReLU(inplace=True))

        self.him = HybridScaleModule(base * 3)

        # 反馈循环：融合特征 + 上一步隐藏 → 新隐藏
        self.feedback = nn.Sequential(
            nn.Conv2d(base * 3 * 2, base * 3, 3, padding=1),
            nn.ReLU(inplace=True),
            HybridScaleModule(base * 3),
        )

        self.dec = nn.Sequential(
            nn.Conv2d(base * 3, base, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(base, hs_channels, 3, padding=1),
        )

    def forward(self, pan, ms, hs):
        target = pan.shape[-2:]
        ms_u = F.interpolate(ms, size=target, mode='bilinear', align_corners=False)
        hs_u = F.interpolate(hs, size=target, mode='bilinear', align_corners=False)
        fp = self.enc_pan(pan)
        fm = self.enc_ms(ms_u)
        fh = self.enc_hs(hs_u)
        h = torch.cat([fp, fm, fh], dim=1)
        h = self.him(h)

        # 反馈迭代
        state = h
        for _ in range(self.feedback_steps):
            state = self.feedback(torch.cat([state, h], dim=1))
        return hs_u + self.dec(state)


if __name__ == '__main__':
    m = MGFEINetSimple(hs_channels=31, ms_channels=4)
    pan = torch.randn(1, 1, 64, 64); ms = torch.randn(1, 4, 32, 32)
    hs = torch.randn(1, 31, 16, 16)
    print('MGFEI-simple out:', m(pan, ms, hs).shape,
          'params=', sum(p.numel() for p in m.parameters()) / 1e6, 'M')
