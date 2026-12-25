"""Step 4: train the latent diffusion model that paints a picture from a plan. Supports `torchrun`."""
import argparse
import os

import torch
import torch.distributed as dist

from .edm import edm_loss
from .features import mirror
from .planner import painter
from .utils import EMA, assert_in_sync, average_gradients, cosine_lr, save_atomic, setup_distributed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="output folder of step 2")
    p.add_argument("--out", required=True)
    p.add_argument("--channels", type=int, default=192, help="192: 174M parameters, 128: 77M")
    p.add_argument("--steps", type=int, default=300_000)
    p.add_argument("--batch", type=int, default=255, help="total over all GPUs")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--final-lr", type=float, default=4e-5)
    args = p.parse_args()

    rank, world, device = setup_distributed()
    if args.batch % world:
        raise SystemExit("--batch must be divisible by the number of GPUs")
    os.makedirs(args.out, exist_ok=True)
    data = torch.load(os.path.join(args.data, "features.pt"), map_location="cpu")
    features, (mean, std) = data["features"].to(device), [v.to(device) for v in data["normalisation"]]
    latents = torch.load(os.path.join(args.data, "latents.pt"), map_location="cpu").flatten(0, 1).to(device)
    n, scale = len(features), 0.5 / latents[::13].float().std().item()

    torch.manual_seed(0)
    model = painter(args.channels).to(device).train()
    if world > 1:
        for v in model.state_dict().values():
            dist.broadcast(v, 0)
    ema, opt = EMA(model, 0.9999), torch.optim.Adam(model.parameters(), lr=args.lr)
    params, start, checkpoint = list(model.parameters()), 0, os.path.join(args.out, "last.pt")
    if os.path.exists(checkpoint):
        saved = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(saved["model"])
        ema.model.load_state_dict(saved["ema"])
        opt.load_state_dict(saved["opt"])
        start = saved["step"]
    torch.manual_seed(1000 * start + rank)

    for step in range(start + 1, args.steps + 1):
        for group in opt.param_groups:
            group["lr"] = cosine_lr(step, args.steps, args.lr, 5000, args.steps // 2, floor=args.final_lr)
        i = torch.randint(0, 2 * n, (args.batch // world,), device=device)      # i >= n: mirrored copies
        f = (features[i % n].float() - mean) / std * 0.5
        model.net.embed.plan = torch.where((i >= n)[:, None], mirror(f), f)
        model.net.embed.keep = (torch.rand(len(i), 1, device=device) >= 0.1).float()
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            loss = edm_loss(model, latents[i].float() * scale)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        average_gradients(params)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        ema.update(model)

        if step % 1000 == 0 and rank == 0:
            print(f"step {step} loss {loss.item():.4f}", flush=True)
        if step % 5000 == 0 or step == args.steps:
            assert_in_sync(model, ema.model)
            if rank == 0:
                save_atomic(dict(model=model.state_dict(), ema=ema.model.state_dict(), opt=opt.state_dict(), step=step), checkpoint)
                if step % 10_000 == 0 or step == args.steps:      # early snapshots double as guides for autoguidance
                    save_atomic(dict(model=ema.model.state_dict(), scale=scale, channels=args.channels),
                                os.path.join(args.out, f"step_{step:07d}.pt"))


if __name__ == "__main__":
    main()
