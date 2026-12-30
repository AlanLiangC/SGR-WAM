"""Spatially grounded action matching using the future position of each gripper."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from ..gpu import Memory
from ..large.model import mlp
from .data import Bank
from .model import Binding, contrast
from .train import fit


def grid(height=16, width=20):
    y, x = torch.meshgrid(
        (torch.arange(height) + 0.5) / height,
        (torch.arange(width) + 0.5) / width,
        indexing="ij",
    )
    return torch.stack([x, y], -1).flatten(0, 1)


def heatmap(uv, points):
    """Soft targets at sub-token precision. The last bin is outside the head view."""
    diff = uv[:, :, None] - points
    distance = (20 * diff[..., 0]).square() + (16 * diff[..., 1]).square()
    target = (-0.5 * distance / (0.85**2)).softmax(-1)
    hidden = ((uv < 0) | (uv > 1)).any(-1, keepdim=True)
    return torch.cat((target * ~hidden, hidden.float()), -1)


class Spatial(Binding):
    """Local image features are pooled at predicted future contact and motion sites."""

    def __init__(self, variant):
        super().__init__("match")
        if variant not in ("local", "goal"):
            raise ValueError(variant)
        self.goal = variant == "goal"
        self.visual = nn.Sequential(
            nn.Conv2d(48, 64, 3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 96, 3, padding=1, bias=False),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
        )
        self.global_view = nn.Sequential(
            nn.Conv2d(96, 128, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv2d(128, 128, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(3200, 256),
            nn.LayerNorm(256),
        )
        self.queries = mlp(448, 384, 8 * 64)
        self.keys = nn.Conv2d(96, 64, 1)
        self.missing = nn.Linear(448, 8)
        self.values = nn.Conv2d(96, 32, 1)
        self.readout = nn.Sequential(nn.Linear(8 * 35, 256), nn.LayerNorm(256))
        self.prior = nn.Sequential(mlp(704, 640, 128), nn.LayerNorm(128))
        self.register_buffer("points", grid())

    def attend(self, view, text, q):
        x = self.visual(view.contiguous(memory_format=torch.channels_last))
        v = self.global_view(x)
        ctx = torch.cat((v, self.language(text), self.proprio(q)), -1)
        query = self.queries(ctx).reshape(len(q), 8, 64)
        head = x[:, :, :16]
        logits = torch.bmm(query, self.keys(head).flatten(2)) * 0.125
        logits = torch.cat((logits, self.missing(ctx).unsqueeze(-1)), -1).float()
        p = logits.softmax(-1)
        local = torch.bmm(p[:, :, :-1], self.values(head).flatten(2).transpose(1, 2))
        uv = p[:, :, :-1] @ self.points
        positions = torch.cat((local, uv * 8, p[:, :, -1:] * 8), -1).flatten(1)
        z = self.prior(torch.cat((ctx, self.readout(positions)), 1))
        return v, z, self.decode(z).float(), logits

    def policy(self, view, text, q):
        return self.attend(view, text, q)[:3]

    def forward(self, view, text, q, u, future):
        _, z, pred, logits = self.attend(view, text, q)
        bc = F.smooth_l1_loss(pred, u, beta=0.08)
        match = contrast(z, self.action(u))
        target = heatmap(future, self.points)
        goal = -(target * logits[:, :4].log_softmax(-1)).sum(-1).mean()
        loss = bc + 0.2 * match + (0.1 if self.goal else 0.0) * goal
        return loss, torch.stack([bc, match, goal]).detach()


class SpatialBank(Bank):
    def __init__(self, device, root):
        super().__init__(device)
        with np.load(root / "targets.npz") as data:
            if (
                str(data["digest"])
                != json.loads(Path("cache/rt50/index.json").read_text())[
                    "control_sha256"
                ]
            ):
                raise ValueError("Camera labels and trajectories differ")
            self.uv = torch.tensor(data["uv"], device=device)
        self.steps = torch.tensor([3, 6], device=device)
        if self.uv.shape != (len(self.q), 2, 2):
            raise ValueError("Wrong target count")

    def batch(self, ids, dynamics):
        x, t, q, u, _ = super().batch(ids, False)
        goal = self.uv[ids[:, None] + self.steps].flatten(1, 2)
        return x, t, q, u, goal


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/spatial"))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--seeds", nargs="+", type=int, default=[17, 71])
    p.set_defaults(selection="retrieval")
    args = p.parse_args()
    rank, world = (
        int(os.environ.get("RANK", "0")),
        int(os.environ.get("WORLD_SIZE", "1")),
    )
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    jobs = [(v, s) for s in args.seeds for v in ("local", "goal")]
    if world > len(jobs) or len(jobs) != len(set(jobs)):
        raise ValueError("Each worker needs a unique run")
    m = Memory(device)
    print("Load spatial supervision", rank, jobs[rank::world], flush=True)
    bank = SpatialBank(device, args.root)
    if rank == 0:
        save_file(bank.metadata(), args.root / "normalization.safetensors")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.default_stream())
    with torch.cuda.stream(stream):
        for v, s in jobs[rank::world]:
            fit(args, bank, m, device, v, s, factory=Spatial)
    stream.synchronize()


if __name__ == "__main__":
    main()
