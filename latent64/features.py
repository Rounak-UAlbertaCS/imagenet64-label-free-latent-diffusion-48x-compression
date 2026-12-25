"""Frozen self-supervised networks. Neither was trained with human labels.

DINOv2-S shapes the autoencoder. MoCo v3 describes images for the generator: one summary of the whole picture and
one of each quarter.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

GLOBAL, QUARTER = 256, 64           # numbers for the whole image, and for each of its four quarters
FEATURES = GLOBAL + 4 * QUARTER     # quarter order: top left, top right, bottom left, bottom right


class Normalize(nn.Module):
    def __init__(self, size, mode):
        super().__init__()
        self.size, self.mode = size, mode
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        return F.interpolate(((x + 1) / 2 - self.mean) / self.std, size=self.size, mode=self.mode, align_corners=False)


class Dino(nn.Module):
    """DINOv2-S feature maps on an 8x8 grid, the same grid as the latent."""

    def __init__(self):
        super().__init__()
        self.net = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval().requires_grad_(False)
        self.prepare = Normalize(112, "bilinear")

    def forward(self, x):
        return self.net.get_intermediate_layers(self.prepare(x), n=[2, 5, 8, 11], reshape=True)


class TransformerBlock(nn.Module):
    def __init__(self, dim=768, heads=12):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.attn, self.mlp = nn.Module(), nn.Module()
        self.attn.qkv, self.attn.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp.fc1, self.mlp.fc2 = nn.Linear(dim, 4 * dim), nn.Linear(4 * dim, dim)

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.attn.qkv(self.norm1(x)).view(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        x = x + self.attn.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c))
        return x + self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x))))


class MoCoV3(nn.Module):
    """MoCo v3 ViT-B/16. Returns the 256-number global feature and the average patch feature of each quarter.

    `weights` is a state dict of the released base encoder, with its projection head saved under `head`.
    """

    def __init__(self, weights=None, dim=768):
        super().__init__()
        self.cls_token, self.pos_embed = nn.Parameter(torch.zeros(1, 1, dim)), nn.Parameter(torch.zeros(1, 197, dim))
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, dim, 16, 16)
        self.blocks = nn.ModuleList([TransformerBlock(dim) for _ in range(12)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.head = nn.Sequential(
            nn.Linear(dim, 4096, bias=False), nn.BatchNorm1d(4096), nn.ReLU(),
            nn.Linear(4096, 4096, bias=False), nn.BatchNorm1d(4096), nn.ReLU(),
            nn.Linear(4096, GLOBAL, bias=False), nn.BatchNorm1d(GLOBAL, affine=False))
        if weights is not None:
            self.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.prepare = Normalize(224, "bicubic")
        self.eval().requires_grad_(False)

    def forward(self, x):
        x = self.patch_embed.proj(self.prepare(x)).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], 1) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        summary = self.head(x[:, 0]).float()
        summary = (summary - summary.mean(1, keepdim=True)) / summary.std(1, keepdim=True)
        return summary, quarter_average(x[:, 1:])


def quarter_average(patches):
    """(B, N, C) patch features on a square grid -> (B, 4, C), one average per image quarter."""
    b, n, c = patches.shape
    side = int(n ** 0.5)
    grid = patches.transpose(1, 2).reshape(b, c, side, side).float()
    return F.adaptive_avg_pool2d(grid, 2).flatten(2).transpose(1, 2)


def mirror(features):
    """Features of the mirrored image: left and right quarters change places, the global part stays."""
    quarters = features[:, GLOBAL:].reshape(len(features), 4, QUARTER)[:, [1, 0, 3, 2]]
    return torch.cat([features[:, :GLOBAL], quarters.flatten(1)], 1)
