"""
最简单的融合基线：纯 Encoder-Decoder（U-Net 风格），不含注意力/Transformer/多尺度。
用于消融对照。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class UNetFusion(nn.Module):
    def __init__(self, pan_channels=1, ms_channels=4, hs_channels=31,
                 base=32, **_):
        super().__init__()
        self.hs_channels = hs_channels
        in_c = pan_channels + ms_channels + hs_channels
        self.enc1 = conv_block(in_c, base)
        self.enc2 = conv_block(base, base * 2)
        self.enc3 = conv_block(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec2 = conv_block(base * 4, base * 2)
        self.dec1 = conv_block(base * 2, base)
        self.out = nn.Conv2d(base, hs_channels, 3, padding=1)

    def forward(self, pan, ms, hs):
        target = pan.shape[-2:]
        ms_u = F.interpolate(ms, size=target, mode='bilinear', align_corners=False)
        hs_u = F.interpolate(hs, size=target, mode='bilinear', align_corners=False)
        x = torch.cat([pan, ms_u, hs_u], dim=1)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(e3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return hs_u + self.out(d1)


if __name__ == '__main__':
    m = UNetFusion(hs_channels=31, ms_channels=4)
    pan = torch.randn(1, 1, 64, 64)
    ms = torch.randn(1, 4, 32, 32)
    hs = torch.randn(1, 31, 16, 16)
    print('UNet out:', m(pan, ms, hs).shape,
          'params=', sum(p.numel() for p in m.parameters()) / 1e6, 'M')
