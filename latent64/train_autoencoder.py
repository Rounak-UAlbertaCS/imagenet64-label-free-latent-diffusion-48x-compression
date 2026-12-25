"""Step 1: train the autoencoder. One GPU: `python -m latent64.train_autoencoder ...`, several: `torchrun`."""
import argparse
import math
import os

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

from . import losses
from .autoencoder import Decoder, Discriminator, Encoder
from .features import Dino
from .utils import EMA, assert_in_sync, average_gradients, load_images, save_atomic, setup_distributed, to_tensor


def learning_rate(step, total, base):
    """Constant for the first 60% of training, then cosine decay to 5%."""
    progress = max(0.0, (step / total - 0.6) / 0.4)
    return base * min(1.0, step / 2000) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", required=True, help="uint8 .npy file of shape (N, 64, 64, 3)")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=340_000)
    p.add_argument("--batch", type=int, default=128, help="total over all GPUs")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gan-start", type=int, default=25_000)
    p.add_argument("--gan-weight", type=float, default=0.1)
    p.add_argument("--noise", type=float, default=0.16)
    args = p.parse_args()

    import lpips
    rank, world, device = setup_distributed()
    if args.batch % world:
        raise SystemExit("--batch must be divisible by the number of GPUs")
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)
    images = load_images(args.images)
    encoder, decoder, critic = Encoder().to(device), Decoder().to(device), Discriminator().to(device)
    project = nn.Conv2d(4, 384, 1).to(device)
    dino, perceptual = Dino().to(device), lpips.LPIPS(net="vgg", verbose=False).to(device).eval().requires_grad_(False)
    ema_encoder, ema_decoder = EMA(encoder, 0.999), EMA(decoder, 0.999)
    params = [*encoder.parameters(), *decoder.parameters(), *project.parameters()]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)
    opt_critic = torch.optim.AdamW(critic.parameters(), lr=1e-4, betas=(0.5, 0.9), weight_decay=1e-4)
    parts = dict(encoder=encoder, decoder=decoder, critic=critic, project=project, ema_encoder=ema_encoder.model,
                 ema_decoder=ema_decoder.model, opt=opt, opt_critic=opt_critic)
    start, averages, checkpoint = 0, [0.0, 0.0], os.path.join(args.out, "last.pt")
    if os.path.exists(checkpoint):
        saved = torch.load(checkpoint, map_location="cpu")
        for name, part in parts.items():
            part.load_state_dict(saved[name])
        start, averages = saved["step"], saved["averages"]
    rng = np.random.RandomState(1000 * start + rank)
    torch.manual_seed(1000 * start + rank)

    for step in range(start + 1, args.steps + 1):
        for group in opt.param_groups:
            group["lr"] = learning_rate(step, args.steps, args.lr)
        x = to_tensor(images[np.sort(rng.randint(0, len(images), args.batch // world))], device)
        flip = torch.rand(len(x), 1, 1, 1, device=device) < 0.5
        x = torch.where(flip, x.flip(3), x)
        use_gan = step > args.gan_start

        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            z = encoder(x)
            y = decoder(losses.add_latent_noise(z, 0.5, args.noise)).float()
            with torch.no_grad():
                meaning = dino(x)[-1]
            loss = ((y - x) ** 2).mean() + 0.5 * perceptual(y, x).mean() + 0.1 * losses.latent_statistics(z)
            loss = loss + 2 * losses.scale_consistency(decoder, z, x) + losses.meaning_alignment(project(z), meaning)
            if use_gan:
                critic.requires_grad_(False)
                fake = losses.augment(y)
                ramp = min(1.0, (step - args.gan_start) / 5000)
                loss = loss - args.gan_weight * ramp * critic(fake, dino(fake)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        average_gradients(params)
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        ema_encoder.update(encoder)
        ema_decoder.update(decoder)

        if use_gan:
            critic.requires_grad_(True)
            real, fake = losses.augment(x), losses.augment(y.detach())
            with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                with torch.no_grad():
                    real_features, fake_features = dino(real), dino(fake)
                score_real, score_fake = critic(real, real_features), critic(fake, fake_features)
            loss_critic = losses.discriminator_loss(score_real, score_fake, *averages)
            means = torch.stack([score_real.mean(), score_fake.mean()]).detach().float()
            if world > 1:
                dist.all_reduce(means)
            averages = [0.99 * a + 0.01 * m for a, m in zip(averages, (means / world).tolist())]
            opt_critic.zero_grad(set_to_none=True)
            loss_critic.backward()
            average_gradients(list(critic.parameters()))
            opt_critic.step()

        if step % 500 == 0 and rank == 0:
            print(f"step {step} loss {loss.item():.4f}", flush=True)
        if step % 5000 == 0 or step == args.steps:
            assert_in_sync(encoder, decoder)
            if rank == 0:
                save_atomic({**{k: v.state_dict() for k, v in parts.items()}, "step": step, "averages": averages}, checkpoint)


if __name__ == "__main__":
    main()
