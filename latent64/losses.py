"""Losses that make a 256-number latent both accurate and easy to generate."""
import torch
import torch.nn.functional as F


def add_latent_noise(z, share, strength):
    """Blur part of the batch with noise, so the decoder learns to forgive the generator's small mistakes."""
    k = int(round(len(z) * share))
    if not k:
        return z
    level = torch.rand(k, 1, 1, 1, device=z.device) * strength
    return torch.cat([(z[:k] + torch.randn_like(z[:k]) * level).clamp(-1, 1), z[k:]])


def scale_consistency(decoder, z, x):
    """Shrinking the latent should give the shrunken image. This keeps the latent smooth."""
    return ((decoder(F.avg_pool2d(z, 2)).float() - F.avg_pool2d(x, 2)) ** 2).mean()


def meaning_alignment(projected, features):
    """Each latent position should agree with what DINOv2 sees there, and relate to the others in the same way."""
    p = F.normalize(projected.float().flatten(2), dim=1)
    f = F.normalize(features.float().flatten(2), dim=1)
    pointwise = F.relu(0.5 - (p * f).sum(1)).mean()
    relations = torch.bmm(p.transpose(1, 2), p) - torch.bmm(f.transpose(1, 2), f)
    return pointwise + F.relu(relations.abs() - 0.25).mean()


def latent_statistics(z):
    """Keep every latent channel centred, with a standard deviation near 0.5."""
    return (z.mean((0, 2, 3)) ** 2 + (z.std((0, 2, 3)) - 0.5) ** 2).sum()


def augment(x, shift=8, cut=8):
    """DiffAugment for the discriminator: a shared shift and one random hole per image."""
    b, _, h, w = x.shape
    dx, dy = torch.randint(0, 2 * shift + 1, (2,)).tolist()
    x = F.pad(x, (shift,) * 4, mode="reflect")[:, :, dy:dy + h, dx:dx + w]
    cy, cx = torch.randint(0, h, (b, 1, 1), device=x.device), torch.randint(0, w, (b, 1, 1), device=x.device)
    rows, cols = torch.arange(h, device=x.device).view(1, h, 1), torch.arange(w, device=x.device).view(1, 1, w)
    hole = ((rows - cy).abs() < cut) & ((cols - cx).abs() < cut)
    return x * ~hole.unsqueeze(1)


def discriminator_loss(real, fake, average_real, average_fake):
    """Hinge loss with the LeCam regulariser, which steadies GAN training."""
    hinge = F.relu(1 - real).mean() + F.relu(1 + fake).mean()
    lecam = F.relu(real - average_fake).pow(2).mean() + F.relu(average_real - fake).pow(2).mean()
    return hinge + 0.01 * lecam
