"""Small 2D U-Net baseline for single-channel CT lesion segmentation."""
import torch
from torch import nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet2D(nn.Module):
    """Four-level encoder-decoder; returns logits shaped [B,1,H,W]."""
    def __init__(self, in_channels=1, out_channels=1, base_channels=16):
        super().__init__()
        c = base_channels
        self.enc1 = DoubleConv(in_channels, c)
        self.enc2 = DoubleConv(c, 2*c)
        self.enc3 = DoubleConv(2*c, 4*c)
        self.enc4 = DoubleConv(4*c, 8*c)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(8*c, 16*c)
        self.up4 = nn.ConvTranspose2d(16*c, 8*c, 2, stride=2)
        self.dec4 = DoubleConv(16*c, 8*c)
        self.up3 = nn.ConvTranspose2d(8*c, 4*c, 2, stride=2)
        self.dec3 = DoubleConv(8*c, 4*c)
        self.up2 = nn.ConvTranspose2d(4*c, 2*c, 2, stride=2)
        self.dec2 = DoubleConv(4*c, 2*c)
        self.up1 = nn.ConvTranspose2d(2*c, c, 2, stride=2)
        self.dec1 = DoubleConv(2*c, c)
        self.head = nn.Conv2d(c, out_channels, 1)

    @staticmethod
    def _join(x, skip):
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat((skip, x), dim=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(self._join(self.up4(b), e4))
        d3 = self.dec3(self._join(self.up3(d4), e3))
        d2 = self.dec2(self._join(self.up2(d3), e2))
        d1 = self.dec1(self._join(self.up1(d2), e1))
        return self.head(d1)
