"""Images, weight averaging, learning rate and multi-GPU helpers."""
import copy
import math
import os

import numpy as np
import torch
import torch.distributed as dist


def load_images(path):
    """Memory-mapped uint8 array of shape (N, 64, 64, 3). Labels are never read."""
    images = np.load(path, mmap_mode="r")
    if images.dtype != np.uint8 or images.shape[1:] != (64, 64, 3):
        raise ValueError(f"expected uint8 images of shape (N, 64, 64, 3), got {images.dtype} {images.shape}")
    return images


def to_tensor(images, device):
    """uint8 NHWC array -> float NCHW tensor in [-1, 1]."""
    return torch.from_numpy(np.ascontiguousarray(images)).to(device).permute(0, 3, 1, 2).float() / 127.5 - 1


def to_uint8(x):
    return ((x.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def save_atomic(obj, path):
    """Write to a temporary file first, so an interrupted job never leaves a broken checkpoint."""
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


class EMA:
    """Exponential moving average of a model's weights."""

    def __init__(self, model, decay):
        self.model, self.decay = copy.deepcopy(model).eval().requires_grad_(False), decay

    @torch.no_grad()
    def update(self, model):
        for averaged, current in zip(self.model.parameters(), model.parameters()):
            averaged.lerp_(current, 1 - self.decay)


def cosine_lr(step, total, base, warmup, decay_start, floor=0.0):
    """Linear warm-up, constant, then cosine decay from `decay_start` down to `floor`."""
    if step < warmup:
        return base * step / warmup
    if step < decay_start:
        return base
    progress = min((step - decay_start) / max(total - decay_start, 1), 1)
    return floor + 0.5 * (base - floor) * (1 + math.cos(math.pi * progress))


def setup_distributed():
    """Returns (rank, number of processes, device). Works with `torchrun` and as a plain script."""
    if "LOCAL_RANK" not in os.environ:
        return 0, 1, torch.device("cuda" if torch.cuda.is_available() else "cpu")
    local = int(os.environ["LOCAL_RANK"])
    cuda = torch.cuda.is_available()
    dist.init_process_group("nccl" if cuda else "gloo")
    if cuda:
        torch.cuda.set_device(local)
    return dist.get_rank(), dist.get_world_size(), torch.device("cuda", local) if cuda else torch.device("cpu")


def average_gradients(parameters):
    """Replace every gradient by its mean over all processes, in one transfer."""
    if not dist.is_initialized():
        return
    grads = [p.grad for p in parameters if p.grad is not None]
    flat = torch.cat([g.flatten() for g in grads])
    dist.all_reduce(flat)
    flat /= dist.get_world_size()
    for grad, mean in zip(grads, flat.split([g.numel() for g in grads])):
        grad.copy_(mean.view_as(grad))


def assert_in_sync(*models):
    """The model copies on all processes must stay exactly equal."""
    if not dist.is_initialized():
        return
    own = torch.stack([sum(v.double().sum() for v in m.state_dict().values()) for m in models])
    every = [torch.empty_like(own) for _ in range(dist.get_world_size())]
    dist.all_gather(every, own)
    if not all(torch.equal(every[0], other) for other in every):
        raise RuntimeError("model copies differ between processes")
