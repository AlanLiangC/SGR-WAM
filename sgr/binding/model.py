"""Factorial ablation of latent dynamics and within-task action matching."""

import torch
from torch import nn
from torch.nn import functional as F

from ..large.model import mlp

BLOCKS = 6
PERIOD = 8
GROUP = 16
VARIANTS = ("direct", "dynamics", "match", "joint", "mixed", "command", "coupled")


def project(x):
    # Keep the entire head view and pool each 8 x 10 wrist to 4 x 5.
    wrists = F.avg_pool2d(x[:, :, 16:], 2).reshape(len(x), 48, 2, 20)
    return torch.cat([x[:, :, :16], wrists], 2)


def direction(x):
    return F.normalize(x.float(), dim=-1)


def contrast(prior, action, size=GROUP):
    """Identify the matching trace. An unmatched demo has no success/failure label."""
    p, a = (direction(t).reshape(-1, size, t.shape[-1]) for t in (prior, action))
    scores = torch.bmm(p, a.transpose(1, 2)).float() / 0.07
    return paired_loss(scores)


def command_contrast(predicted, target, size=GROUP):
    """Compare decoded joint paths directly, with a robust distance for far-away arms."""
    pred, demo = [x.float().reshape(-1, size, x.shape[-1]) for x in (predicted, target)]
    mse = (pred[:, :, None] - demo[:, None, :]).square().mean(-1)
    return paired_loss(-(mse + 1e-3).log() / 0.35)


def paired_loss(scores):
    groups, size, _ = scores.shape
    target = torch.arange(size, device=scores.device).repeat(groups)

    def loss(logits):
        return F.cross_entropy(logits.reshape(-1, size), target)

    return (loss(scores) + loss(scores.transpose(1, 2))) / 2


class Binding(nn.Module):
    """No time, task index, future or candidate identity enters the visual policy."""

    def __init__(self, variant):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.match = variant in ("joint", "match", "mixed", "coupled")
        self.command = variant in ("command", "coupled")
        self.mixed = variant == "mixed"
        self.dynamics = variant in ("dynamics", "joint")
        self.visual = nn.Sequential(
            nn.Conv2d(48, 96, 3, 2, 1, bias=False),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
            nn.Conv2d(96, 128, 3, 2, 1, bias=False),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(128 * 5 * 5, 256),
            nn.LayerNorm(256),
        )
        self.language = nn.Sequential(
            nn.LayerNorm(4096), nn.Linear(4096, 128), nn.LayerNorm(128)
        )
        self.proprio = nn.Linear(14, 64)
        self.prior = nn.Sequential(mlp(448, 512, 128), nn.LayerNorm(128))
        self.decode = mlp(128, 384, BLOCKS * 14)
        # Identical initial shared parameters within each paired seed.
        if self.match:
            self.action = nn.Sequential(
                nn.Linear(BLOCKS * 14, 384),
                nn.SiLU(),
                mlp(384, 384, 128),
                nn.LayerNorm(128),
            )
        if self.dynamics:
            self.inverse = nn.Sequential(mlp(512, 512, 128), nn.LayerNorm(128))
            self.predict = mlp(384, 512, 256)

    def policy(self, view, text, q):
        v = self.visual(view.contiguous(memory_format=torch.channels_last))
        z = self.prior(torch.cat([v, self.language(text), self.proprio(q)], -1))
        return v, z, self.decode(z).float()

    def forward(self, view, text, q, u, future=None):
        v, z, pred = self.policy(view, text, q)
        loss = bc = F.mse_loss(pred, u)
        match = dyn = bc.new_zeros(())
        if self.match:
            a = self.action(u)
            if self.mixed:
                # Same batch, encoder, pairs and compute. Mix the 16-way distractors.
                def interleave(x):
                    return x.view(-1, GROUP, x.shape[-1]).transpose(0, 1).reshape_as(x)

                z_match, a = interleave(z), interleave(a)
            else:
                z_match = z
            match = contrast(z_match, a)
            loss = loss + 0.2 * match
        if self.dynamics:
            other = self.visual(future.contiguous(memory_format=torch.channels_last))
            inv = self.inverse(torch.cat([v, other], 1))
            guess = self.predict(torch.cat([v, inv], 1))
            dyn = (
                F.mse_loss(self.decode(inv).float(), u)
                + 1
                - F.cosine_similarity(z.float(), inv.detach().float()).mean()
                + 1
                - F.cosine_similarity(guess.float(), other.detach().float()).mean()
            )
            loss = loss + dyn
        if self.command:
            decoded = command_contrast(pred, u)
            loss = loss + 0.2 * decoded
            return loss, torch.stack([bc, match, decoded]).detach()
        return loss, torch.stack([bc, match, dyn]).detach()
