"""Visual verification and a corrective flow sharing the same horizon as the nominal policy."""

import torch
from torch import nn
from torch.nn import functional as F
from ..flow import training_times
from ..large.model import Config


class Correction(nn.Module):
    def __init__(self, stats, language=False, continuation=False):
        super().__init__()
        self.cfg = Config()
        for key in ("q_mean", "q_std", "scale", "low", "high"):
            self.register_buffer(key, torch.tensor(stats[key], dtype=torch.float32))
        self.encoder = nn.Sequential(
            nn.Conv2d(48, 64, 3, 2, 1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 64, 3, 2, 1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(64 * 6 * 5, 192),
            nn.LayerNorm(192),
        )
        self.lang = nn.Linear(1024, 192, bias=False) if language else None
        self.verify = nn.Sequential(nn.Linear(192, 96), nn.SiLU(), nn.Linear(96, 1))
        self.control = nn.Sequential(
            nn.Linear(192 + 14, 256), nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, 256)
        )
        self.noisy = nn.Linear(24 * 15, 256)
        self.future = nn.Sequential(
            nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, 24 * 14)
        )
        if continuation:
            self.recenter = nn.Linear(14, 192, bias=False)
            self.follow = nn.Sequential(nn.Linear(192, 96), nn.SiLU(), nn.Linear(96, 1))

    def observe(self, z, text=None):
        h = self.encoder(z.contiguous(memory_format=torch.channels_last))
        if self.lang is not None:
            h = h + self.lang(text)
        return h, self.verify(h).flatten().float()

    def context(self, h, q):
        return self.control(torch.cat([h, (q - self.q_mean) / self.q_std], 1))

    def velocity(self, context, x, t):
        a = self.noisy(torch.cat([x, t], -1).flatten(1))
        clean = self.future(context + a).view(-1, 24, 14).float()
        return (clean - x) / (1 - t)

    def tracking(self, h, q, origin):
        tracked = h + self.recenter((q - origin) / self.scale)
        return tracked, self.follow(tracked).flatten().float()

    def forward(self, release, captions, pair, other, text, q, action, extra=None):
        # Positive/negative branches share joint inputs, caption and augmentation.
        batch = len(q)
        pair = pair + torch.randn_like(pair[:, :1]) * 0.045
        z = torch.cat([pair.flatten(0, 1), other, release])
        if self.lang is not None:
            captions = torch.cat([text.repeat_interleave(2, 0), text, captions])
        h, logits = self.observe(z, captions)
        keep, retry = logits[: 2 * batch].reshape(-1, 2).unbind(1)
        retain = logits[2 * batch :]
        guard = F.softplus(keep).mean() + F.softplus(-retry).mean()
        guard = (
            guard + F.softplus(keep - retry + 2.0).mean() + F.softplus(retain).mean()
        )
        # A demonstration only constrains retention. It is never labeled as a lift.
        reps = h[1 : 2 * batch : 2]
        if extra is not None:
            z2 = extra["z"] + torch.randn_like(extra["z"]) * 0.05
            q2 = extra["q"] + 0.008 * torch.randn_like(extra["q"])
            h2, p = self.tracking(self.observe(z2)[0], q2, extra["origin"])
            guard = guard + F.binary_cross_entropy_with_logits(p, extra["keep"].float())
            reps = torch.cat([reps, h2])
            q = torch.cat([q, q2])
            action = torch.cat([action, extra["u"]])
        ctx = self.context(reps, q + 0.003 * torch.randn_like(q))
        u = (action - q[:, None]) / self.scale
        t, _ = training_times(u, self.cfg.period)
        eps = torch.randn_like(u)
        v = self.velocity(ctx, torch.lerp(eps, u, t), t)
        err = ((1 - t) * (v - u + eps)).square()
        cost = err.mean((1, 2)) + err[:, :8].mean((1, 2))
        flow = cost[:batch].mean()
        if extra is not None:
            mask = extra["keep"].float()
            flow = flow + (cost[batch:] * mask).sum() / mask.sum().clamp_min(1)
        return guard + flow, torch.stack(
            [guard.detach(), flow.detach(), (retain > 0).float().mean()]
        )
