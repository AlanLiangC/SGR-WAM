"""A small action flow and a semantic transition model sharing a visual memory."""

from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from .attention import read_patches
from .observations import ACTION_DIM, CAMERAS, HEIGHT, WIDTH


@dataclass(frozen=True)
class Config:
    text_dim: int
    horizon: int = 24
    width: int = 192
    queries: int = 4
    critic: str = "full"

    def __post_init__(self):
        if self.critic not in ("full", "no_action", "no_image"):
            raise ValueError(f"Unknown ablation {self.critic}")
        if (
            self.width % 4
            or min(self.width, self.horizon, self.queries, self.text_dim) < 1
        ):
            raise ValueError("Positive dimensions, width divisible by four, required")


class Context(NamedTuple):
    memory: torch.Tensor
    state: torch.Tensor
    policy: torch.Tensor | None
    cached: bool = False


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.SiLU(),
            nn.Linear(2 * width, width),
        )

    def forward(self, x):
        return x + self.ff(x)


def visual_backbone(weights):
    net = resnet18(weights=None)
    if weights is not None:
        path = Path(weights)
        if not path.is_file():
            raise FileNotFoundError(f"Missing local ResNet-18 weights: {path}")
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    # The highest-resolution 256-channel feature grid. Save this trunk in the
    # deployed checkpoint, so a policy server never downloads ImageNet weights.
    return nn.Sequential(*list(net.children())[:7]).requires_grad_(False).eval()


class WAM(nn.Module):
    def __init__(self, cfg, stats, backbone=None):
        super().__init__()
        self.cfg = cfg
        w, n = cfg.width, cfg.horizon * ACTION_DIM
        self.vision = visual_backbone(backbone)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        )
        for name in ("q_mean", "q_std", "scale", "low", "high"):
            value = torch.tensor(stats[name], dtype=torch.float32)
            if value.shape != (ACTION_DIM,) or not value.isfinite().all():
                raise ValueError(f"Invalid {name} in training statistics")
            self.register_buffer(name, value)
        if (
            (self.scale <= 0).any()
            or (self.q_std <= 0).any()
            or (self.low > self.high).any()
        ):
            raise ValueError("Invalid training normalisation bounds")
        tokens = len(CAMERAS) * (HEIGHT // 16) * (WIDTH // 16)
        self.patch = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, w))
        self.position = nn.Parameter(torch.randn(1, tokens, w) * 0.02)
        self.language = nn.Sequential(
            nn.LayerNorm(cfg.text_dim), nn.Linear(cfg.text_dim, w)
        )
        self.proprio = nn.Linear(ACTION_DIM, w)
        self.queries = nn.Parameter(torch.randn(1, cfg.queries, w) * 0.02)
        self.read = nn.MultiheadAttention(w, 4, batch_first=True)
        self.policy_context = nn.Sequential(
            nn.LayerNorm(w * (cfg.queries + 1)), nn.Linear(w * (cfg.queries + 1), 2 * w)
        )
        self.noisy = nn.Linear(n + 1, 2 * w)
        self.flow = nn.Sequential(
            Block(2 * w),
            Block(2 * w),
            Block(2 * w),
            nn.LayerNorm(2 * w),
            nn.Linear(2 * w, n),
        )
        self.command = nn.Sequential(nn.Linear(n, w), nn.SiLU(), nn.Linear(w, w))
        self.effect = nn.Sequential(
            nn.LayerNorm(2 * w), nn.Linear(2 * w, w), nn.SiLU(), nn.Linear(w, 1)
        )

    def train(self, mode=True):
        super().train(mode)
        self.vision.eval()
        return self

    @torch.no_grad()
    def visual_tokens(self, rgb):
        """The only image computation that is independent of trainable weights."""
        if rgb.shape[1:] != (len(CAMERAS), HEIGHT, WIDTH, 3):
            raise ValueError(f"Invalid camera tensor shape {rgb.shape}")
        x = rgb.flatten(0, 1).permute(0, 3, 1, 2).float() / 255
        maps = self.vision((x - self.mean) / self.std)
        return maps.permute(0, 2, 3, 1).reshape(len(rgb), -1, 256)

    def encode(self, rgb, q, text):
        # One image pass per state, irrespective of the number of candidates.
        return self.encode_tokens(self.visual_tokens(rgb), q, text)

    def attend(self, query, memory, cached):
        if cached:
            return read_patches(self, memory, query)
        return self.read(query, memory, memory, need_weights=False)[0]

    def encode_tokens(self, tokens, q, text, *, policy=True, cached=False):
        memory = tokens if cached else self.patch(tokens) + self.position
        state = self.proprio((q - self.q_mean) / self.q_std) + self.language(text)
        if not policy:
            return Context(memory, state, None, cached)
        focus = self.attend(state[:, None] + self.queries, memory, cached)
        policy = self.policy_context(torch.cat((state, focus.flatten(1)), dim=-1))
        return Context(memory, state, policy, cached)

    def normalise(self, q, action):
        return (action - q[:, None]) / self.scale

    def velocity(self, context, x, time):
        # x is [B, K, H, D]. K can be one for training or many for ranking.
        inp = torch.cat((x.flatten(2), time), -1)
        return self.flow(self.noisy(inp) + context.policy[:, None]).reshape_as(x)

    def flow_loss(self, context, q, action):
        target = self.normalise(q, action)[:, None]
        noise = torch.randn_like(target)
        t = torch.rand(len(q), 1, 1, device=q.device)
        x = torch.lerp(noise, target, t[..., None])
        return F.mse_loss(self.velocity(context, x, t).float(), target - noise)

    def logits(self, context, q, candidates):
        """Score the proposed future *commands*, never their resulting observations."""
        if candidates.ndim != 4 or candidates.shape[2:] != (
            self.cfg.horizon,
            ACTION_DIM,
        ):
            raise ValueError("Expected [batch, candidates, horizon, joints]")
        delta = (candidates - q[:, None, None]) / self.scale
        if self.cfg.critic == "no_action":
            delta = torch.zeros_like(delta)
        query = context.state[:, None] + self.command(delta.flatten(2))
        glimpse = (
            torch.zeros_like(query)
            if self.cfg.critic == "no_image"
            else self.attend(query, context.memory, context.cached)
        )
        return self.effect(torch.cat((query, glimpse), dim=-1)).squeeze(-1).float()

    def outcome_loss(self, context, q, action, y):
        labels = y.float()
        if not torch.all((labels == 0) | (labels == 1)):
            raise ValueError(
                "Unobserved outcomes must be masked out before computing BCE"
            )
        return F.binary_cross_entropy_with_logits(
            self.logits(context, q, action[:, None])[:, 0], labels
        )

    @torch.no_grad()
    def propose(self, context, q, noise, steps=6):
        if steps < 1 or noise.shape[2:] != (self.cfg.horizon, ACTION_DIM):
            raise ValueError("Incompatible sampling shape or integration steps")
        x = noise
        for i in range(steps):
            t = x.new_full((*x.shape[:2], 1), i / steps)
            x = x + self.velocity(context, x, t).float() / steps
        commands = q[:, None, None] + x * self.scale
        return torch.clamp(commands, self.low, self.high)

    def counts(self):
        return {
            name: sum(
                p.numel() for p in self.parameters() if p.requires_grad == trainable
            )
            for name, trainable in (("trainable", True), ("frozen", False))
        }
