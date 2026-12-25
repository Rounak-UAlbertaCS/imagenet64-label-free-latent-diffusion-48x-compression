"""Step 5: plan, paint and decode new images. With --reference, also reports FID."""
import argparse
import os

import numpy as np
import torch

from .autoencoder import Decoder
from .edm import autoguided, heun_sample
from .planner import follow, painter, plan, region_model, scene_model
from .utils import to_uint8


def load_painter(path, device):
    saved = torch.load(path, map_location="cpu")
    model = painter(saved["channels"]).to(device).eval().requires_grad_(False)
    model.load_state_dict(saved["model"])
    return model, saved["scale"]


@torch.no_grad()
def generate(n, scene, regions, model, scale, decoder, generator, device, guide=None, weight=0.0, steps=32):
    """n images as uint8 (n, 3, 64, 64)."""
    plans = plan(scene, regions, n, generator, device, steps)
    noise = torch.randn(n, 4, 8, 8, generator=generator).to(device)
    denoise = autoguided(follow(model, plans), follow(guide, plans) if guide is not None else None, weight)
    latents = heun_sample(denoise, noise, steps=steps) / scale
    return to_uint8(decoder(latents.float().clamp(-1, 1)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--autoencoder", required=True)
    p.add_argument("--planner", required=True, help="output folder of step 3")
    p.add_argument("--painter", required=True, help="step_XXXXXXX.pt from step 4")
    p.add_argument("--guide", help="an earlier step_XXXXXXX.pt of the same run")
    p.add_argument("--weight", type=float, default=1.0)
    p.add_argument("--num", type=int, default=96)
    p.add_argument("--batch", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--reference", help=".npz with mu and sigma of the training images")
    args = p.parse_args()

    from PIL import Image
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    decoder = Decoder().to(device).eval()
    decoder.load_state_dict(torch.load(args.autoencoder, map_location="cpu")["ema_decoder"])
    scene, regions = scene_model().to(device).eval(), region_model().to(device).eval()
    scene.load_state_dict(torch.load(os.path.join(args.planner, "scene.pt"), map_location="cpu"))
    regions.load_state_dict(torch.load(os.path.join(args.planner, "regions.pt"), map_location="cpu"))
    model, scale = load_painter(args.painter, device)
    guide = load_painter(args.guide, device)[0] if args.guide else None
    if args.reference:
        from pytorch_fid.fid_score import calculate_frechet_distance
        from pytorch_fid.inception import InceptionV3
        inception, activations = InceptionV3([3]).to(device).eval(), []

    generator, done = torch.Generator().manual_seed(args.seed), 0
    while done < args.num:
        batch = generate(min(args.batch, args.num - done), scene, regions, model, scale, decoder, generator, device, guide, args.weight)
        for i, image in enumerate(batch.permute(0, 2, 3, 1).cpu().numpy()):
            Image.fromarray(image).save(os.path.join(args.out, f"{done + i:06d}.png"))
        if args.reference:
            with torch.no_grad():
                activations.append(inception(batch.float() / 255)[0].flatten(1).double().cpu())
        done += len(batch)
    if args.reference:
        a, ref = torch.cat(activations), np.load(args.reference)
        print(f"FID on {done} images: {calculate_frechet_distance(a.mean(0).numpy(), torch.cov(a.T).numpy(), ref['mu'], ref['sigma']):.3f}")


if __name__ == "__main__":
    main()
