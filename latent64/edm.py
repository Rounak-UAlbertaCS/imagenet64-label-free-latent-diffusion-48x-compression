"""EDM preconditioning, loss and Heun sampler (Karras et al., 2022), plus autoguidance (Karras et al., 2024)."""
import torch
import torch.nn as nn

from .unet import UNet

SIGMA_DATA = 0.5


class Denoiser(nn.Module):
    """Wraps the UNet so that `denoiser(x, sigma)` predicts the clean latent."""

    def __init__(self, **unet_config):
        super().__init__()
        self.config = unet_config
        self.net = UNet(**unet_config)

    def forward(self, x, sigma):
        sigma = torch.as_tensor(sigma, dtype=x.dtype, device=x.device).expand(x.shape[0])
        s = sigma.view(-1, 1, 1, 1)
        total = (s ** 2 + SIGMA_DATA ** 2).sqrt()
        c_skip, c_out, c_in = SIGMA_DATA ** 2 / total ** 2, s * SIGMA_DATA / total, 1 / total
        return c_skip * x + c_out * self.net(c_in * x, sigma.log() / 4)


def edm_loss(denoiser, clean, p_mean=-1.2, p_std=1.2):
    """Weighted denoising loss with log-normal noise levels."""
    sigma = (torch.randn(len(clean), device=clean.device) * p_std + p_mean).exp()
    s = sigma.view(-1, 1, 1, 1)
    weight = (s ** 2 + SIGMA_DATA ** 2) / (s * SIGMA_DATA) ** 2
    denoised = denoiser(clean + torch.randn_like(clean) * s, sigma)
    return (weight * (denoised - clean) ** 2).mean()


def autoguided(model, guide=None, weight=0.0):
    """Return D(x) + w * (D(x) - D_guide(x)): push the model away from a weaker version of itself.

    No class labels are used, so generation stays unconditional. Here the guide is an early
    checkpoint of the same training run. Papers that write D_guide + w' * (D - D_guide) use w' = 1 + w.
    """
    def denoise(x, sigma):
        d = model(x, sigma)
        if guide is not None and weight:
            d = d + weight * (d - guide(x, sigma))
        return d
    return denoise


def karras_sigmas(steps, sigma_max=80.0, sigma_min=0.002, rho=7.0, device="cpu"):
    i = torch.linspace(0, 1, steps, dtype=torch.float64, device=device)
    return (sigma_max ** (1 / rho) + i * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho


@torch.no_grad()
def heun_sample(denoise, noise, steps=64, stop_sigma=0.10, sigma_max=80.0):
    """Second-order Heun sampler that stops at `stop_sigma` and returns the denoised estimate there."""
    sigmas = karras_sigmas(steps, sigma_max, stop_sigma, device=noise.device)

    def d_fn(x, sigma):
        return denoise(x.float(), sigma.float()).double()

    x = noise.double() * sigmas[0]
    for cur, nxt in zip(sigmas[:-1], sigmas[1:]):
        slope = (x - d_fn(x, cur)) / cur
        x_euler = x + (nxt - cur) * slope
        slope_next = (x_euler - d_fn(x_euler, nxt)) / nxt
        x = x + (nxt - cur) * 0.5 * (slope + slope_next)
    return d_fn(x, sigmas[-1]).float()
