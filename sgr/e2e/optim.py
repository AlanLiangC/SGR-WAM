"""Single-node sharded AdamW for a replicated BF16 MoT and FP32 semantic layers.

Each worker accumulates into contiguous views during the microbatches. Once per
update it reduce-scatters gradients, clips a single global norm and updates its
FP32 master slices. An all-gather restores identical model weights on every rank.
"""

import hashlib
import json
import math

import torch
import torch.distributed as dist
from torch import nn


def buckets(named, cap):
    current = []
    count = 0
    for name, p in named:
        if not p.is_contiguous():
            raise ValueError(f"Noncontiguous parameter {name}")
        if current and (p.dtype != current[-1][1].dtype or count + p.numel() > cap):
            yield current
            count = 0
            current = []
        current.append((name, p))
        count += p.numel()
    if current:
        yield current


def groups(parts):
    new, trained = [], []
    for name, p in parts["semantic"].named_parameters():
        inherited = name.startswith(
            (
                "spatial.",
                "evidence.",
                "verify.",
                "world.",
                "branch.",
                "goals.intent.",
                "goals.inverse.",
            )
        )
        (trained if inherited else new).append((name, p))
    # Keep this insertion order for both a staged run and a direct joint resume.
    return dict(
        extra=new,
        prior=trained,
        **{
            name: list(parts[name].named_parameters())
            for name in ("action", "video", "proprio", "motion")
            if name in parts
        },
    )


class Bucket:
    def __init__(self, named, rank, world):
        self.named = named
        self.rank = rank
        self.world = world
        data = named[0][1]
        n = sum(p.numel() for _, p in named)
        width = math.ceil(n / world)
        self.data = data.new_zeros(width * world)
        for (_, p), view in zip(named, self.views(self.data), strict=True):
            view.copy_(p.detach())
            p.data = view
        self.master = nn.Parameter(
            self.data.view(world, width)[rank].to(torch.float32, copy=True)
        )
        self.grads = None
        self.width = width

    def views(self, tensor):
        offset = 0
        for _, p in self.named:
            yield tensor[offset : offset + p.numel()].view_as(p)
            offset += p.numel()

    @torch.no_grad()
    def zero(self):
        if self.grads is None:
            self.grads = torch.zeros_like(self.data)
            for (_, p), view in zip(self.named, self.views(self.grads), strict=True):
                p.grad = view
        else:
            self.grads.zero_()

    def release(self):
        for _, p in self.named:
            p.grad = None
        self.master.grad = None
        self.grads = None

    @torch.no_grad()
    def reduce(self):
        if self.world == 1:
            self.master.grad = self.grads.float()
            return
        local = self.grads.new_empty(self.width)
        dist.reduce_scatter_tensor(local, self.grads)
        self.master.grad = local.float().div_(self.world)

    @torch.no_grad()
    def publish(self):
        if self.world == 1:
            self.data.copy_(self.master)
        else:
            dist.all_gather_into_tensor(self.data, self.master.to(self.data.dtype))


class ShardedAdam:
    def __init__(self, parts, config, rank, world, cap=64 * 1024**2):
        self.rank, self.world = rank, world
        self.cap = cap
        self.config = config
        self.named = groups(parts)
        self.active = {}
        self.opt = None
        self.device = next(next(iter(parts.values())).parameters()).device
        if world > 1 and (dist.get_rank() != rank or dist.get_world_size() != world):
            raise ValueError("Distributed optimizer rank mismatch")
        ids = [id(p) for g in self.named.values() for _, p in g]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate trainable parameter")

    @torch.no_grad()
    def activate(self):
        for name, named in self.named.items():
            if not named:
                continue
            flags = {p.requires_grad for _, p in named}
            if len(flags) != 1 or (name in self.active and False in flags):
                raise ValueError(f"Inconsistent trainability {name}")
            if name in self.active or not named[0][1].requires_grad:
                continue
            group = [Bucket(d, self.rank, self.world) for d in buckets(named, self.cap)]
            self.active[name] = group
            options = {
                "params": [x.master for x in group],
                "name": name,
                "lr": self.config["lr"][name],
            }
            if self.opt is None:
                self.opt = torch.optim.AdamW(
                    [options],
                    betas=tuple(self.config["betas"]),
                    weight_decay=self.config["decay"],
                    fused=self.device.type == "cuda",
                    foreach=False,
                )
            else:
                self.opt.add_param_group(options)
        if self.opt is None:
            raise ValueError("No parameters in the active phase")

    @property
    def blocks(self):
        return [x for group in self.active.values() for x in group]

    def fingerprint(self):
        layout = {
            name: [
                [(key, list(v.shape), str(v.dtype)) for key, v in b.named] for b in vals
            ]
            for name, vals in self.active.items()
        }
        return hashlib.sha256(json.dumps(layout).encode()).hexdigest()

    def zero(self):
        for b in self.blocks:
            b.zero()

    def release(self):
        for b in self.blocks:
            b.release()

    @torch.no_grad()
    def step(self, lr):
        for group in self.opt.param_groups:
            group["lr"] = lr[group["name"]]
        blocks = self.blocks
        for b in blocks:
            b.reduce()
        gradients = [b.master.grad for b in blocks]
        squares = torch.stack(torch._foreach_norm(gradients, 2)).square().sum()
        if self.world > 1:
            dist.all_reduce(squares)
        norm = torch.sqrt(squares)
        if not torch.isfinite(norm):
            raise FloatingPointError("Nonfinite global gradient, update canceled")
        torch._foreach_mul_(
            gradients, (self.config["clip"] / (norm + 1e-6)).clamp_max_(1)
        )
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        for b in blocks:
            b.publish()
        return norm

    def state(self):
        return {
            "layout": self.fingerprint(),
            "master": [b.master.detach() for b in self.blocks],
            "opt": self.opt.state_dict(),
            "world": self.world,
            "rank": self.rank,
        }

    @torch.no_grad()
    def restore(self, state):
        if (state["layout"], state["rank"], state["world"]) != (
            self.fingerprint(),
            self.rank,
            self.world,
        ):
            raise ValueError("Checkpoint does not match optimizer layout")
        self.opt.load_state_dict(state["opt"])
        for b, x in zip(self.blocks, state["master"], strict=True):
            b.master.copy_(x)
            b.publish()
