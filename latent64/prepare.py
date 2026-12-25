"""Step 2: turn every training image into a latent (also mirrored) and a description of its scene and four regions."""
import argparse
import os

import torch

from .autoencoder import Encoder
from .features import FEATURES, GLOBAL, QUARTER, MoCoV3
from .utils import load_images, save_atomic, to_tensor


def fit_pca(quarters, components=QUARTER):
    """Mean and main directions of the quarter features, from a (N, C) sample."""
    mean = quarters.mean(0)
    _, vectors = torch.linalg.eigh(torch.cov(quarters.T).double())
    return mean, vectors[:, -components:].flip(1).float()


def normalisation(features):
    """Mean and standard deviation per number, shared by the four quarters so that mirroring stays exact."""
    mean, std = features.float().mean(0), features.float().std(0)
    for v in (mean, std):
        v[GLOBAL:] = v[GLOBAL:].view(4, QUARTER).mean(0).repeat(4)
    return mean, std


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", required=True)
    p.add_argument("--autoencoder", required=True, help="last.pt from step 1")
    p.add_argument("--moco", required=True, help="MoCo v3 ViT-B weights, see features.MoCoV3")
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=250)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    images = load_images(args.images)
    encoder = Encoder().to(device).eval()
    encoder.load_state_dict(torch.load(args.autoencoder, map_location="cpu")["ema_encoder"])
    moco = MoCoV3(args.moco).to(device)
    n = len(images)
    latents, scenes, quarters = torch.empty(2, n, 4, 8, 8).half(), torch.empty(n, GLOBAL).half(), torch.empty(n, 4, 768).half()
    for s in range(0, n, args.batch):
        x = to_tensor(images[s:s + args.batch], device)
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            a, b, (scene, quarter) = encoder(x), encoder(x.flip(3)), moco(x)
        latents[0, s:s + len(x)], latents[1, s:s + len(x)] = a.half().cpu(), b.half().cpu()
        scenes[s:s + len(x)], quarters[s:s + len(x)] = scene.half().cpu(), quarter.half().cpu()

    sample = torch.randperm(n, generator=torch.Generator().manual_seed(0))[:100_000]
    mean, directions = fit_pca(quarters[sample].flatten(0, 1).float().to(device))
    reduced = torch.cat([((q.float().to(device) - mean) @ directions).flatten(1).half().cpu() for q in quarters.split(20_000)])
    features = torch.cat([scenes, reduced], 1)
    assert features.shape == (n, FEATURES)
    save_atomic(latents, os.path.join(args.out, "latents.pt"))
    save_atomic(dict(features=features, normalisation=normalisation(features[sample])), os.path.join(args.out, "features.pt"))


if __name__ == "__main__":
    main()
