"""The planner: imagines what a picture is about before any picture exists.

Stage 1 generates a description of the whole scene. Stage 2 generates one description per quarter that fits it.
Both are small MLP diffusion models over self-supervised features, so no labels or text are involved.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .edm import Denoiser, heun_sample
from .features import FEATURES, GLOBAL, QUARTER
from .unet import NoiseEmbedding, zero_init


class MLPBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm, self.fc1 = nn.LayerNorm(width), nn.Linear(width, width)
        self.fc2, self.emb = zero_init(nn.Linear(width, width)), nn.Linear(width, width)

    def forward(self, x, emb):
        return x + self.fc2(F.silu(self.fc1(F.silu(self.norm(x))) + self.emb(emb)))


class FeatureNet(nn.Module):
    """Denoises a feature vector, optionally given another one (`self.condition`)."""

    def __init__(self, size, condition_size=0, width=1536, depth=12):
        super().__init__()
        self.input, self.noise = nn.Linear(size, width), NoiseEmbedding(256, width)
        self.blocks = nn.ModuleList([MLPBlock(width) for _ in range(depth)])
        self.output = nn.Sequential(nn.LayerNorm(width), nn.SiLU(), zero_init(nn.Linear(width, size)))
        self.embed_condition = None
        if condition_size:
            self.embed_condition = nn.Sequential(nn.Linear(condition_size, width), nn.SiLU(), nn.Linear(width, width))
        self.condition = None

    def forward(self, x, c_noise):
        h, emb = self.input(x.flatten(1)), self.noise(c_noise)
        if self.embed_condition is not None:
            emb = emb + self.embed_condition(self.condition * 2)
        for block in self.blocks:
            h = block(h, emb)
        return self.output(h)[:, :, None, None]


class FeatureDenoiser(Denoiser):
    """Treats a feature vector as a (C, 1, 1) image, so the EDM loss and sampler can be reused."""

    def __init__(self, size, condition_size=0, **config):
        nn.Module.__init__(self)
        self.size, self.net = size, FeatureNet(size, condition_size, **config)


def scene_model(**config):
    return FeatureDenoiser(GLOBAL, **config)


def region_model(**config):
    return FeatureDenoiser(4 * QUARTER, condition_size=GLOBAL, **config)


@torch.no_grad()
def plan(scene, regions, n, generator, device, steps=32):
    """Generate n complete plans: whole scene first, then the four regions that belong to it."""
    def draw(model):
        noise = torch.randn(n, model.size, 1, 1, generator=generator).to(device)
        return heun_sample(model, noise, steps=steps, stop_sigma=0.01).flatten(1)

    overall = draw(scene)
    regions.net.condition = overall
    return torch.cat([overall, draw(regions)], 1)


class PlanEmbedding(nn.Module):
    """Adds the whole plan to the noise-level embedding that steers every UNet block."""

    def __init__(self, base, width):
        super().__init__()
        self.base = base
        self.project = nn.Sequential(nn.Linear(FEATURES, width), nn.SiLU(), zero_init(nn.Linear(width, width)))
        self.plan, self.keep = None, None

    def forward(self, c_noise):
        emb = self.base(c_noise)
        if self.plan is None:
            return emb
        h = self.project(self.plan * 2)
        return emb + (h if self.keep is None else h * self.keep)


class RegionInput(nn.Module):
    """Places each region's description on its own quarter of the 8x8 latent."""

    def __init__(self, conv, embedding, channels, hidden):
        super().__init__()
        self.conv = conv
        self._embedding = [embedding]       # in a list, so its weights are not registered twice
        self.project = nn.Sequential(nn.Conv2d(QUARTER, hidden, 1), nn.SiLU(), zero_init(nn.Conv2d(hidden, channels, 3, padding=1)))

    def forward(self, x):
        h, embedding = self.conv(x), self._embedding[0]
        if embedding.plan is None:
            return h
        grid = (embedding.plan[:, GLOBAL:] * 2).reshape(len(x), 4, QUARTER).transpose(1, 2).reshape(len(x), QUARTER, 2, 2)
        placed = self.project(F.interpolate(grid, scale_factor=4, mode="nearest"))
        return h + (placed if embedding.keep is None else placed * embedding.keep[:, :, None, None])


def painter(channels=128, num_blocks=8):
    """The latent diffusion model that turns a plan into a 4x8x8 latent. 128 channels: 77M parameters, 192: 174M."""
    model = Denoiser(channels=channels, num_blocks=num_blocks, dropout=0.0)
    model.net.embed = PlanEmbedding(model.net.embed, 4 * channels)
    model.net.conv_in = RegionInput(model.net.conv_in, model.net.embed, channels, channels)
    return model


def follow(model, plan_features):
    """The painter as a function (x, sigma) that follows the given plans. None paints without a plan."""
    def denoise(x, sigma):
        model.net.embed.plan, model.net.embed.keep = plan_features, None
        return model(x, sigma).float()
    return denoise
