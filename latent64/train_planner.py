"""Step 3: train the planner, first the whole-scene model and then the four-region model."""
import argparse
import os

import torch

from .edm import edm_loss
from .features import GLOBAL, mirror
from .planner import region_model, scene_model
from .utils import EMA, cosine_lr, save_atomic


def train(model, make_batch, steps, lr=1e-4):
    ema, opt = EMA(model, 0.9999), torch.optim.Adam(model.parameters(), lr=lr)
    device = next(model.parameters()).device
    for step in range(1, steps + 1):
        for group in opt.param_groups:
            group["lr"] = cosine_lr(step, steps, lr, 2000, steps // 2)
        target, model.net.condition = make_batch()
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            loss = edm_loss(model, target[:, :, None, None])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema.update(model)
        if step % 1000 == 0:
            print(f"step {step} loss {loss.item():.4f}", flush=True)
    return ema.model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="output folder of step 2")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=50_000)
    p.add_argument("--batch", type=int, default=1024)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    data = torch.load(os.path.join(args.data, "features.pt"), map_location="cpu")
    features, (mean, std) = data["features"].to(device), [v.to(device) for v in data["normalisation"]]

    def draw():
        f = (features[torch.randint(0, len(features), (args.batch,), device=device)].float() - mean) / std * 0.5
        return torch.where(torch.rand(len(f), 1, device=device) < 0.5, mirror(f), f)

    def scene_batch():
        return draw()[:, :GLOBAL], None

    def region_batch():
        f = draw()
        scene = f[:, :GLOBAL]       # a little noise, because at sampling time the scene is generated, not real
        return f[:, GLOBAL:], scene + torch.randn_like(scene) * torch.rand(len(f), 1, device=device) * 0.15

    save_atomic(train(scene_model().to(device), scene_batch, args.steps).state_dict(), os.path.join(args.out, "scene.pt"))
    save_atomic(train(region_model().to(device), region_batch, args.steps).state_dict(), os.path.join(args.out, "regions.pt"))


if __name__ == "__main__":
    main()
