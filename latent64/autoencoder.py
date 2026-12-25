"""Autoencoder: 3x64x64 image <-> 4x8x8 latent, 12,288 values <-> 256 values."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .unet import SelfAttention, zero_init


class ResidualBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(32, c_in), nn.Conv2d(c_in, c_out, 3, padding=1)
        self.norm2, self.conv2 = nn.GroupNorm(32, c_out), zero_init(nn.Conv2d(c_out, c_out, 3, padding=1))
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        return self.skip(x) + self.conv2(F.silu(self.norm2(self.conv1(F.silu(self.norm1(x))))))


class Encoder(nn.Module):
    """28.4M parameters. Not needed for generation, so its size does not affect the final model."""

    def __init__(self, channels=(96, 192, 384, 512), blocks=(1, 2, 2, 2)):
        super().__init__()
        c = channels[0]
        layers = [nn.Conv2d(3, c, 3, padding=1)]
        for level, width in enumerate(channels):
            for _ in range(blocks[level]):
                layers.append(ResidualBlock(c, width))
                c = width
            if level < len(channels) - 1:
                layers.append(nn.Conv2d(c, c, 3, stride=2, padding=1))
        layers += [SelfAttention(c), ResidualBlock(c, c), SelfAttention(c), ResidualBlock(c, c)]
        self.net = nn.Sequential(*layers, nn.GroupNorm(32, c), nn.SiLU(), nn.Conv2d(c, 4, 3, padding=1))

    def forward(self, x):
        return torch.tanh(self.net(x).float())


class Decoder(nn.Module):
    """12.4M parameters, 24.8 MB at 16-bit."""

    def __init__(self, channels=(320, 288, 160, 96), blocks=(1, 2, 2, 1)):
        super().__init__()
        c = channels[0]
        layers = [nn.Conv2d(4, c, 3, padding=1), ResidualBlock(c, c), SelfAttention(c), ResidualBlock(c, c)]
        for level, width in enumerate(channels):
            for _ in range(blocks[level]):
                layers.append(ResidualBlock(c, width))
                c = width
            if level < len(channels) - 1:
                layers += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(c, c, 3, padding=1)]
        self.net = nn.Sequential(*layers, nn.GroupNorm(32, c), nn.SiLU(), nn.Conv2d(c, 3, 3, padding=1))

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    """Judges realism from frozen DINOv2 features (meaning) and from pixels (texture)."""

    def __init__(self, feature_channels=384, layers=4):
        super().__init__()
        sn = nn.utils.spectral_norm

        def head():
            return nn.Sequential(sn(nn.Conv2d(feature_channels, 128, 3, padding=1)), nn.LeakyReLU(0.2), sn(nn.Conv2d(128, 1, 1)))

        self.heads = nn.ModuleList([head() for _ in range(layers)])
        self.pixels = nn.Sequential(
            sn(nn.Conv2d(3, 64, 3, padding=1)), nn.LeakyReLU(0.2), sn(nn.Conv2d(64, 128, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(128, 256, 4, 2, 1)), nn.LeakyReLU(0.2), sn(nn.Conv2d(256, 1, 3, padding=1)))

    def forward(self, x, features):
        maps = [head(f) for head, f in zip(self.heads, features)] + [self.pixels(x)]
        return torch.stack([m.float().flatten(1).mean(1) for m in maps], 1).mean(1)
