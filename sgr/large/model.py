"""Large semantic world-action transformer over single-frame Wan latents."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from ..flow import training_times


@dataclass(frozen=True)
class Config:
    width: int = 512
    visual_layers: int = 4
    queries: int = 8
    slots: int = 3
    hidden: int = 1024
    layers: int = 16
    text_dim: int = 1024
    period: int = 8
    horizon: int = 24
    threshold: float = 0.55
    proprio_dropout: float = 0.4


class Instruction(NamedTuple):
    keys: torch.Tensor
    values: torch.Tensor
    goals: torch.Tensor


def mlp(d, h, out):
    return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h), nn.SiLU(), nn.Linear(h, out))


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.pre = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.ff = mlp(width, 4 * width, width)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = (
            self.qkv(self.pre(x))
            .reshape(b, n, 3, d // 64, 64)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        y = F.scaled_dot_product_attention(q, k, v)
        x = x + self.out(y.transpose(1, 2).reshape(b, n, d))
        return x + self.ff(x)


class LargeWAM(nn.Module):
    def __init__(self, cfg, stats):
        super().__init__()
        self.cfg = cfg
        w, h = cfg.width, cfg.hidden
        for name in ("q_mean", "q_std", "scale", "low", "high"):
            self.register_buffer(name, torch.tensor(stats[name], dtype=torch.float32))
        self.kv = nn.Sequential(
            nn.LayerNorm(cfg.text_dim), nn.Linear(cfg.text_dim, 2 * w)
        )
        self.slot = nn.Parameter(torch.randn(cfg.slots, w) * 0.3)
        self.goal = nn.Sequential(Block(w), nn.LayerNorm(w))
        self.patch = nn.Linear(48 * 4, w)
        self.pos = nn.Parameter(torch.randn(120, w) * 0.1)
        self.queries = nn.Parameter(torch.randn(cfg.queries, w) * 0.3)
        self.visual = nn.Sequential(*[Block(w) for _ in range(cfg.visual_layers)])
        self.norm = nn.LayerNorm(w)
        self.pool = nn.Linear(cfg.queries * w, w)
        self.gate = mlp(w * 2, w, 1)
        self.phase = mlp(w, w, cfg.slots)
        self.intent = mlp(w * 2, 2 * w, w)
        self.inverse = nn.Linear(w, cfg.period * 14)
        self.transition = mlp(2 * w + cfg.period * 14, 4 * w, w)
        self.proprio = nn.Linear(15, w)
        self.prefix = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, h))
        self.act = nn.Linear(14, h)
        self.time = nn.Sequential(nn.Linear(64, h), nn.SiLU(), nn.Linear(h, h))
        self.register_buffer("freq", torch.exp(torch.linspace(0, 4, 32)))
        self.order = nn.Parameter(torch.randn(cfg.horizon + cfg.queries + 4, h) * 0.15)
        self.expert = nn.Sequential(*[Block(h) for _ in range(cfg.layers)])
        self.output = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, 14))
        # Control depth-dependent residual variance at initialization.
        with torch.no_grad():
            for stack in (self.visual, self.expert):
                for block in stack:
                    for weight in (block.out.weight, block.ff[-1].weight):
                        weight.mul_((2 * len(stack)) ** -0.5)

    def instruction(self, tokens):
        k, v = self.kv(tokens).chunk(2, -1)
        score = self.slot @ k.transpose(1, 2) / self.cfg.width**0.5
        score = score.masked_fill((tokens.abs().sum(-1) == 0)[:, None], -torch.inf)
        goals = self.goal(score.softmax(-1) @ v + self.slot)
        return Instruction(k, v, goals)

    def bottleneck(self, patches, goal):
        x = (
            patches.reshape(-1, 48, 12, 2, 10, 2)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(-1, 120, 192)
        )
        x = self.patch(x)
        queries = goal[:, None] + self.queries
        joint = torch.cat([queries.to(x.dtype), x + self.pos.to(x.dtype)], 1)
        local = self.norm(self.visual(joint)[:, : self.cfg.queries])
        z = self.pool(local.flatten(1))
        return torch.cat((z[:, None], local.to(z.dtype)), 1)

    def progress(self, z, g):
        return self.gate(torch.cat([z[:, 0], g], -1)).flatten().float()

    def operator(self, z, g):
        return self.intent(torch.cat([z[:, 0], g], -1))

    def future(self, z, g, u):
        actions = u[:, : self.cfg.period].flatten(1)
        return (z[:, 0] + self.transition(torch.cat([z[:, 0], g, actions], -1)))[
            :, None
        ]

    def context(self, z, g, q, prob):
        s = (q - self.q_mean) / self.q_std
        if self.training:
            mask = torch.rand_like(prob)[:, None]
            s = torch.where(
                mask < self.cfg.proprio_dropout,
                torch.where(
                    mask < self.cfg.proprio_dropout / 4,
                    0.0,
                    s + 0.12 * torch.randn_like(s),
                ),
                s,
            )
        proprio = self.proprio(torch.cat([s, prob[:, None]], 1))
        intent = self.operator(z, g.detach())
        return self.prefix(
            torch.cat([z, g[:, None], intent[:, None], proprio[:, None]], 1)
        )

    def velocity(self, context, x, t):
        a = t * self.freq
        y = self.act(x) + self.time(torch.cat([a.sin(), a.cos()], -1))
        tokens = torch.cat((context, y), 1)
        pred = self.expert(tokens + self.order.to(tokens.dtype))
        clean = self.output(pred[:, -x.shape[1] :]).float()
        return (clean - x) / (1 - t)

    def normalize(self, q, action):
        return (action - q[:, None]) / self.scale

    def decode(self, q, normalized):
        return (q[:, None] + normalized * self.scale).clamp(self.low, self.high)

    def forward(self, rgb, future_rgb, tokens, q, action, info):
        query, y, y_next, teach, physical, valid, has_next, known = info.unbind(1)
        k = query.long()
        goals = self.instruction(tokens).goals
        ix = torch.arange(len(k), device=k.device)
        active = (k + y.long()).clamp_max(self.cfg.slots - 1)
        goal = goals[ix, k]
        g = goals[ix, active]
        z = self.bottleneck(rgb, goal)
        with torch.no_grad():
            target = self.bottleneck(future_rgb, goal)[:, 0]
        logit = self.progress(z, goal)
        ctx = self.context(z, g, q, logit.sigmoid())
        u = self.normalize(q, action)
        t, _ = training_times(u, self.cfg.period)
        eps = torch.randn_like(u)
        v = self.velocity(ctx, torch.lerp(eps, u, t), t)
        error = ((1 - t) * (v - u + eps)).square().mean(-1)
        mask = (
            torch.arange(self.cfg.horizon, device=k.device)[None] < valid[:, None]
        ).float()

        def avg(x, weight):
            return (x * weight).sum() / weight.sum().clamp_min(1)

        n = self.cfg.period
        flow = 0.5 * (
            avg(error, mask * teach[:, None])
            + avg(error[:, :n], mask[:, :n] * teach[:, None])
        )
        z_hat = self.future(z, goal, u)
        seen = self.operator(z, target)
        wanted = self.operator(z, g.detach())
        readable = (self.inverse(seen).float() - u[:, :n].flatten(1)).square().mean(1)
        planned = (self.inverse(wanted).float() - u[:, :n].flatten(1)).square().mean(1)
        intent = avg(readable, has_next) + avg(
            1 - F.cosine_similarity(seen.float(), wanted.float()) + planned,
            teach * has_next,
        )
        weight = (1 + physical * 2) * known
        gate = avg(
            F.binary_cross_entropy_with_logits(logit, y, reduction="none"), weight
        )
        dyn = F.smooth_l1_loss(
            z_hat[:, 0].float(), target.float(), reduction="none"
        ).mean(1)
        forecast = F.binary_cross_entropy_with_logits(
            self.progress(z_hat, goal), y_next, reduction="none"
        )
        world = avg(dyn, has_next) + avg(forecast, weight * has_next)
        phase = F.cross_entropy(self.phase(z[:, 0]), active)
        total = flow + 0.10 * intent + 0.12 * gate + 0.08 * world + 0.025 * phase
        return total, torch.stack(
            [x.detach() for x in (flow, intent, gate, world, phase)]
        )
