"""Joint semantic dynamics and rolling action flow. No task ids or privileged poses."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from .flow import training_times
from .observations import ACTION_DIM, CAMERAS, HEIGHT, WIDTH


@dataclass(frozen=True)
class Config:
    horizon: int = 24
    period: int = 4
    slots: int = 12
    width: int = 256
    queries: int = 4
    text_dim: int = 1024
    hidden: int = 768
    layers: int = 4
    threshold: float = 0.55
    proprio_dropout: float = 0.4

    def __post_init__(self):
        if (
            self.period < 1
            or self.horizon % self.period
            or self.slots < 2
            or not 0 <= self.proprio_dropout <= 1
        ):
            raise ValueError("Invalid flow, goals or dropout")


class Instruction(NamedTuple):
    keys: torch.Tensor
    values: torch.Tensor
    goals: torch.Tensor


def mlp(d, h, out):
    return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h), nn.SiLU(), nn.Linear(h, out))


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.ff = mlp(width, 2 * width, width)

    def forward(self, x):
        return x + self.ff(x)


class CrossAttention(nn.Module):
    """Separate softmax per view. Keys and values use the same frozen patch basis."""

    def __init__(self, cfg):
        super().__init__()
        self.query = nn.Sequential(nn.LayerNorm(cfg.width), nn.Linear(cfg.width, 256))
        self.out = nn.Linear(256, cfg.width)
        self.refine = Residual(cfg.width)

    def forward(self, queries, patches, position):
        # [B,C,Q,D] attends [B,C,HW,D]. Applying the linear key projection
        # to the queries instead saves a dense trainable pass over every patch.
        q = self.query(queries)
        scores = q @ patches.transpose(-1, -2) + q @ position.transpose(-1, -2)
        weights = (scores / 16.0).softmax(-1)
        return self.refine(queries + self.out(weights @ patches + weights @ position))


class WAM(nn.Module):
    def __init__(self, cfg, stats, backbone=None):
        super().__init__()
        self.cfg = cfg
        trunk = resnet18(weights=None)
        if backbone is not None:
            trunk.load_state_dict(
                torch.load(backbone, map_location="cpu", weights_only=True)
            )
        self.vision = (
            nn.Sequential(*list(trunk.children())[:7]).requires_grad_(False).eval()
        )
        for key, value in (
            ("mean", [0.485, 0.456, 0.406]),
            ("std", [0.229, 0.224, 0.225]),
        ):
            self.register_buffer(key, torch.tensor(value)[None, :, None, None])
        for key in ("q_mean", "q_std", "scale", "low", "high"):
            value = torch.tensor(stats[key], dtype=torch.float32)
            if value.shape != (ACTION_DIM,) or not value.isfinite().all():
                raise ValueError(f"Invalid normalization {key}")
            self.register_buffer(key, value)
        if min(self.q_std.min(), self.scale.min()) <= 0 or (self.high < self.low).any():
            raise ValueError("Invalid units")
        w, h = cfg.width, cfg.hidden
        self.kv = nn.Sequential(
            nn.LayerNorm(cfg.text_dim), nn.Linear(cfg.text_dim, 2 * w)
        )
        self.slot = nn.Parameter(torch.randn(cfg.slots, w) * 0.4)
        self.goal = nn.Sequential(Residual(w), nn.LayerNorm(w))
        self.pos = nn.Parameter(
            torch.randn(1, len(CAMERAS), HEIGHT // 16 * (WIDTH // 16), 256) * 0.25
        )
        self.query = nn.Parameter(torch.randn(1, len(CAMERAS), cfg.queries, w) * 0.5)
        self.reads = nn.ModuleList(CrossAttention(cfg) for _ in range(2))
        visual = w * len(CAMERAS) * cfg.queries
        self.compress = nn.Sequential(
            nn.LayerNorm(visual), nn.Linear(visual, w), Residual(w), nn.LayerNorm(w)
        )
        self.gate = mlp(2 * w, w, 1)
        self.phase = mlp(w, w, cfg.slots)
        self.intent = mlp(2 * w, 2 * w, w)
        self.inverse = nn.Linear(w, ACTION_DIM * cfg.period)
        self.transition = mlp(2 * w + ACTION_DIM * cfg.period, 2 * w, w)
        self.proprio = nn.Linear(ACTION_DIM, w)
        self.condition = nn.Sequential(nn.LayerNorm(4 * w + 1), nn.Linear(4 * w + 1, h))
        n = cfg.horizon * ACTION_DIM
        self.input = nn.Linear(n + cfg.horizon, h)
        self.expert = nn.Sequential(
            *[Residual(h) for _ in range(cfg.layers)], nn.LayerNorm(h), nn.Linear(h, n)
        )

    def train(self, mode=True):
        super().train(mode)
        self.vision.eval()
        return self

    @torch.no_grad()
    def visual_tokens(self, rgb):
        if tuple(rgb.shape[1:]) != (len(CAMERAS), HEIGHT, WIDTH, 3):
            raise ValueError(f"Unexpected image {rgb.shape}")
        x = rgb.flatten(0, 1).permute(0, 3, 1, 2).float() / 255
        grid = self.vision((x - self.mean) / self.std).permute(0, 2, 3, 1)
        return F.layer_norm(grid.float().reshape(len(rgb), -1, 256), (256,))

    def instruction(self, tokens):
        k, v = self.kv(tokens).chunk(2, -1)
        mask = tokens.abs().sum(-1) == 0
        a = (self.slot @ k.transpose(1, 2)) / (self.cfg.width**0.5)
        a = a.masked_fill(mask[:, None], -torch.inf).softmax(-1)
        return Instruction(k, v, self.goal(a @ v + self.slot))

    def bottleneck(self, patches, goal):
        x = self.query + goal[:, None, None]
        patches = patches.reshape(len(patches), len(CAMERAS), -1, 256)
        for read in self.reads:
            x = read(x, patches, self.pos)
        return self.compress(x.flatten(1))

    def progress(self, z, goal):
        return self.gate(torch.cat((z, goal), -1)).flatten()

    def operator(self, z, target):
        return self.intent(torch.cat((z, target), -1))

    def future(self, z, g, u):
        cmd = u[:, : self.cfg.period].flatten(1)
        return z + self.transition(torch.cat((z, g, cmd), -1))

    def context(self, z, g, q, prob):
        s = (q - self.q_mean) / self.q_std
        if self.training:
            mask = torch.rand(len(q), 1, device=q.device)
            s = torch.where(
                mask < self.cfg.proprio_dropout,
                torch.where(
                    mask < self.cfg.proprio_dropout / 4,
                    0.0,
                    s + 0.12 * torch.randn_like(s),
                ),
                s,
            )
        intent = self.operator(z, g.detach())
        return self.condition(
            torch.cat([z, g, intent, self.proprio(s), prob[:, None]], -1)
        )

    def velocity(self, context, x, t):
        # Clean-endpoint parameterisation of the linear rectified flow.
        clean = self.expert(
            context + self.input(torch.cat((x.flatten(1), t.squeeze(2)), 1))
        )
        return (clean.reshape_as(x).float() - x) / (1.0 - t)

    def normalize(self, q, action):
        return (action - q[:, None]) / self.scale

    def decode(self, q, normalized):
        return (q[:, None] + self.scale * normalized).clamp(self.low, self.high)


def weighted(values, mask):
    return (values * mask).sum() / mask.sum().clamp_min(1)


def losses(net, batch, tokens):
    # The dataset contains the ACTIVE slot and a verifier query, which may
    # be the preceding one at an observed transition. Only gate labels can
    # authorize that one-step advance during teacher forcing.
    x, x_next, q, action, info = batch
    text, query, y, y_next, teach, physical = info.unbind(1)
    goals = net.instruction(tokens).goals
    k = query.long()
    active = (k + y.long()).clamp_max(net.cfg.slots - 1)
    g = goals[text.long(), k]
    z = net.bottleneck(x, g)
    with torch.no_grad():
        z_next = net.bottleneck(x_next, g)
    p = net.progress(z, g)
    next_g = goals[text.long(), active]
    context = net.context(z, next_g, q, p.sigmoid())
    u = net.normalize(q, action)
    # Failed actions provide dynamics/effect labels only. No failed sample
    # contributes to imitation or to the desired-action decoder.
    t, _ = training_times(u, net.cfg.period)
    eps = torch.randn_like(u)
    v = net.velocity(context, torch.lerp(eps, u, t), t)
    # Weight the velocity error by remaining time squared (endpoint MSE).
    error = ((1.0 - t) * (v - (u - eps))).square().mean(-1)
    near = error[:, : net.cfg.period].mean(1)
    flow = weighted(0.5 * (error.mean(1) + near), teach)
    z_hat = net.future(z, g, u)
    forecast = net.progress(z_hat, g)
    dynamics = F.smooth_l1_loss(z_hat.float(), z_next.float())
    observed = net.operator(z, z_next)
    planned = net.operator(z, next_g.detach())
    ref = u[:, : net.cfg.period].flatten(1)
    readable = F.mse_loss(net.inverse(observed).float(), ref)
    align = 1.0 - F.cosine_similarity(observed.float(), planned.float())
    iso = readable + weighted(
        align + (net.inverse(planned).float() - ref).square().mean(1), teach
    )
    strength = 1.0 + 2.0 * physical
    gate = weighted(
        F.binary_cross_entropy_with_logits(p, y, reduction="none"), strength
    )
    world = (
        weighted(
            F.binary_cross_entropy_with_logits(forecast, y_next, reduction="none"),
            strength,
        )
        + dynamics
    )
    phase = F.cross_entropy(net.phase(z).float(), active)
    total = flow + 0.10 * iso + 0.12 * gate + 0.08 * world + 0.025 * phase
    return total, torch.stack([a.detach() for a in (flow, iso, gate, world, phase)])
