"""UNet backbone for small latents, written from the ADM / EDM papers.

The default configuration has two levels (8x8 and 4x4), eight residual blocks per level and
self-attention at both resolutions.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def zero_init(module):
    """Zero a layer's parameters so its residual branch starts as the identity."""
    for p in module.parameters():
        nn.init.zeros_(p)
    return module


class NoiseEmbedding(nn.Module):
    """Sinusoidal embedding of the noise level, followed by a two-layer MLP."""

    def __init__(self, channels, out_channels):
        super().__init__()
        self.channels = channels
        self.mlp = nn.Sequential(nn.Linear(channels, out_channels), nn.SiLU(), nn.Linear(out_channels, out_channels))

    def forward(self, c_noise):
        half = self.channels // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=c_noise.device) / half)
        angles = c_noise[:, None] * freqs[None]
        return self.mlp(torch.cat([angles.cos(), angles.sin()], dim=1))


class ResBlock(nn.Module):
    """Residual block with scale-shift conditioning and optional 2x resampling."""

    def __init__(self, c_in, c_out, c_emb, dropout, resample=None):
        super().__init__()
        self.resample = resample
        self.norm1, self.conv1 = nn.GroupNorm(32, c_in), nn.Conv2d(c_in, c_out, 3, padding=1)
        self.emb = nn.Linear(c_emb, 2 * c_out)
        self.norm2, self.drop = nn.GroupNorm(32, c_out), nn.Dropout(dropout)
        self.conv2 = zero_init(nn.Conv2d(c_out, c_out, 3, padding=1))
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def _resize(self, x):
        if self.resample == "down":
            return F.avg_pool2d(x, 2)
        if self.resample == "up":
            return F.interpolate(x, scale_factor=2, mode="nearest")
        return x

    def forward(self, x, emb):
        h = self.conv1(self._resize(F.silu(self.norm1(x))))
        scale, shift = self.emb(F.silu(emb))[:, :, None, None].chunk(2, dim=1)
        h = self.conv2(self.drop(F.silu(self.norm2(h) * (1 + scale) + shift)))
        return self.skip(self._resize(x)) + h


class SelfAttention(nn.Module):
    def __init__(self, channels, head_channels=64):
        super().__init__()
        self.heads = max(channels // head_channels, 1)
        self.norm, self.qkv = nn.GroupNorm(32, channels), nn.Conv2d(channels, 3 * channels, 1)
        self.proj = zero_init(nn.Conv2d(channels, channels, 1))

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h * w).transpose(-1, -2).unbind(1)
        out = F.scaled_dot_product_attention(q, k, v)
        return x + self.proj(out.transpose(-1, -2).reshape(b, c, h, w))


class Block(nn.Module):
    """Residual block followed by self-attention when enabled."""

    def __init__(self, c_in, c_out, c_emb, dropout, attention):
        super().__init__()
        self.res = ResBlock(c_in, c_out, c_emb, dropout)
        self.attn = SelfAttention(c_out) if attention else nn.Identity()

    def forward(self, x, emb):
        return self.attn(self.res(x, emb))


class UNet(nn.Module):
    def __init__(self, in_channels=4, resolution=8, channels=128, channel_mult=(2, 2), num_blocks=8,
                 attention_resolutions=(8, 4), dropout=0.13):
        super().__init__()
        c_emb = channels * 4
        self.embed = NoiseEmbedding(channels, c_emb)
        self.conv_in = nn.Conv2d(in_channels, channels, 3, padding=1)

        self.encoder, skips, c, res = nn.ModuleList(), [channels], channels, resolution
        for level, mult in enumerate(channel_mult):
            for _ in range(num_blocks):
                self.encoder.append(Block(c, channels * mult, c_emb, dropout, res in attention_resolutions))
                c = channels * mult
                skips.append(c)
            if level < len(channel_mult) - 1:
                self.encoder.append(ResBlock(c, c, c_emb, dropout, resample="down"))
                skips.append(c)
                res //= 2

        self.middle = nn.ModuleList([Block(c, c, c_emb, dropout, True), Block(c, c, c_emb, dropout, False)])

        self.decoder = nn.ModuleList()
        for level, mult in reversed(list(enumerate(channel_mult))):
            for _ in range(num_blocks + 1):
                self.decoder.append(Block(c + skips.pop(), channels * mult, c_emb, dropout, res in attention_resolutions))
                c = channels * mult
            if level > 0:
                self.decoder.append(ResBlock(c, c, c_emb, dropout, resample="up"))
                res *= 2
        self.out = nn.Sequential(nn.GroupNorm(32, c), nn.SiLU(), zero_init(nn.Conv2d(c, in_channels, 3, padding=1)))

    def forward(self, x, c_noise):
        emb = self.embed(c_noise)
        x = self.conv_in(x)
        skips = [x]
        for layer in self.encoder:
            x = layer(x, emb)
            skips.append(x)
        for layer in self.middle:
            x = layer(x, emb)
        for layer in self.decoder:
            if isinstance(layer, Block):
                x = torch.cat([x, skips.pop()], dim=1)
            x = layer(x, emb)
        return self.out(x)
