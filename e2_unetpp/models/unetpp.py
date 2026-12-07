"""UNet++ for binary 2D lesion segmentation (no deep supervision)."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class UNetPlusPlus(nn.Module):
    """Nested U-Net with one final output head and no auxiliary heads."""

    def __init__(self, in_channels: int = 1, out_channels: int = 1,
                 base_channels: int = 16, depth: int = 4) -> None:
        super().__init__()
        if depth < 2:
            raise ValueError("depth must be at least 2")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.depth = depth
        self.channels = [base_channels * (2 ** level) for level in range(depth + 1)]
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.encoders = nn.ModuleList([
            ConvBlock(in_channels if level == 0 else self.channels[level - 1],
                      self.channels[level])
            for level in range(depth + 1)
        ])

        # x[i,j] concatenates x[i,0..j-1] and the upsampled x[i+1,j-1].
        self.nested = nn.ModuleDict()
        for column in range(1, depth + 1):
            for level in range(depth - column + 1):
                in_ch = self.channels[level] * column + self.channels[level + 1]
                self.nested[f"{level}_{column}"] = ConvBlock(in_ch, self.channels[level])

        self.output = nn.Conv2d(self.channels[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        nodes: dict[tuple[int, int], torch.Tensor] = {}
        nodes[(0, 0)] = self.encoders[0](x)
        for level in range(1, self.depth + 1):
            nodes[(level, 0)] = self.encoders[level](self.pool(nodes[(level - 1, 0)]))

        for column in range(1, self.depth + 1):
            for level in range(self.depth - column + 1):
                up = F.interpolate(nodes[(level + 1, column - 1)],
                                   size=nodes[(level, 0)].shape[-2:],
                                   mode="bilinear", align_corners=False)
                dense_skip = [nodes[(level, prior)] for prior in range(column)]
                nodes[(level, column)] = self.nested[f"{level}_{column}"](
                    torch.cat([*dense_skip, up], dim=1)
                )

        return self.output(nodes[(0, self.depth)])


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
