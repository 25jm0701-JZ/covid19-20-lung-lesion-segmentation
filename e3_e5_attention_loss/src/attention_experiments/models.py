import torch
from torch import nn


def double_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class AttentionGate(nn.Module):
    """Additive spatial attention. The decoder and skip have the same grid."""

    def __init__(self, channels):
        super().__init__()
        intermediate = max(1, channels // 2)
        self.skip_projection = nn.Conv2d(channels, intermediate, 1)
        self.decoder_projection = nn.Conv2d(channels, intermediate, 1)
        self.score = nn.Conv2d(intermediate, 1, 1)

    def forward(self, skip, decoder):
        combined = self.skip_projection(skip) + self.decoder_projection(decoder)
        coefficient = self.score(combined.relu()).sigmoid()
        return skip * coefficient


class UNet(nn.Module):
    """Standard 2D U-Net with an optional gate on each encoder skip."""

    def __init__(self, channels=(16, 32, 64, 128, 256), attention=False, in_channels=1,
                 deep_supervision=False):
        super().__init__()
        self.encoder = nn.ModuleList(
            double_conv(source, target)
            for source, target in zip((in_channels, *channels), channels[:-1])
        )
        self.bottleneck = double_conv(channels[-2], channels[-1])
        self.pool = nn.MaxPool2d(2)
        self.upsample = nn.ModuleList(
            nn.ConvTranspose2d(source, target, 2, stride=2)
            for source, target in zip(channels[:0:-1], channels[-2::-1])
        )
        self.gates = nn.ModuleList(
            AttentionGate(width) if attention else nn.Identity()
            for width in channels[-2::-1]
        )
        self.decoder = nn.ModuleList(
            double_conv(2 * width, width) for width in channels[-2::-1]
        )
        self.head = nn.Conv2d(channels[0], 1, 1)
        self.attention = attention
        self.auxiliary_heads = nn.ModuleList(
            nn.Conv2d(width, 1, 1) for width in (channels[2], channels[1])
        ) if deep_supervision else None

    def forward(self, image):
        skips = []
        feature = image
        for encoder in self.encoder:
            feature = encoder(feature)
            skips.append(feature)
            feature = self.pool(feature)
        feature = self.bottleneck(feature)
        auxiliary = []
        for level, (upsample, gate, decoder, skip) in enumerate(zip(
            self.upsample, self.gates, self.decoder, reversed(skips)
        )):
            feature = upsample(feature)
            if self.attention:
                skip = gate(skip, feature)
            feature = decoder(torch.cat((feature, skip), dim=1))
            if self.training and self.auxiliary_heads is not None and level in (1, 2):
                auxiliary.append(self.auxiliary_heads[level - 1](feature))
        logits = self.head(feature)
        return (logits, *auxiliary) if auxiliary else logits


def build_model(config):
    if config.get("architecture") == "nested_unet":
        from .e2_reference import NestedUNet

        return NestedUNet(config, e4_attention=config["attention"])
    return UNet(tuple(config["channels"]), attention=config["attention"],
                in_channels=config.get("in_channels", 1),
                deep_supervision=config.get("deep_supervision", False))
