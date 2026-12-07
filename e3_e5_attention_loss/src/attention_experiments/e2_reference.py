"""The submitted UNet++ backbone and its optional E4 skip gates."""

import torch
from torch import nn
from torch.nn import functional as F

from .io import load_checkpoint
from .models import AttentionGate


def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class NestedUNet(nn.Module):
    def __init__(self, config, e4_attention=False):
        super().__init__()
        self.depth = config["depth"]
        channels = [config["base_channels"] * (2 ** i) for i in range(self.depth + 1)]
        self.pool = nn.MaxPool2d(2)
        self.encoders = nn.ModuleList(
            conv_block(source, target) for source, target
            in zip((config["in_channels"], *channels), channels)
        )
        self.nested = nn.ModuleDict({
            f"{row}_{column}": conv_block(channels[row]*column+channels[row+1], channels[row])
            for column in range(1, self.depth+1) for row in range(self.depth-column+1)
        })
        self.output = nn.Conv2d(channels[0], config["out_channels"], 1)
        self.e4_attention = e4_attention
        if e4_attention:
            self.gates = nn.ModuleList(AttentionGate(width) for width in channels[:-1])
            self.upsample = nn.ModuleList(
                nn.ConvTranspose2d(source, target, 2, stride=2)
                for source, target in zip(channels[1:], channels[:-1])
            )
            self.skip_gain = nn.Parameter(torch.zeros(self.depth))

    def forward(self, image):
        nodes = {(0, 0): self.encoders[0](image)}
        for row in range(1, self.depth+1):
            nodes[row, 0] = self.encoders[row](self.pool(nodes[row-1, 0]))
        for column in range(1, self.depth+1):
            for row in range(self.depth-column+1):
                nested = [nodes[row, earlier] for earlier in range(column)]
                deeper = nodes[row+1, column-1]
                up = F.interpolate(deeper, size=nodes[row, 0].shape[-2:],
                                   mode="bilinear", align_corners=False)
                if self.e4_attention and column == self.depth - row:
                    skip = nested[0]
                    gated = self.gates[row](skip, self.upsample[row](deeper))
                    gain = .5 * self.skip_gain[row].tanh().to(skip.dtype)
                    nested[0] = skip + gain * (2 * gated - skip)
                nodes[row, column] = self.nested[f"{row}_{column}"](torch.cat((*nested, up), dim=1))
        return self.output(nodes[0, self.depth])


def load_e2(path, device):
    checkpoint = load_checkpoint(path)
    model = NestedUNet(checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.to(device, memory_format=torch.channels_last).eval()
