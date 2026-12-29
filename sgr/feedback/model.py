"""A visual contact query, its predicted outcome and the corrective action flow."""

import torch
from torch import nn
from torch.nn import functional as F

from ..flow import training_times
from ..large.model import Config, mlp
from .contact import CLOSED


def conv(n, m):
    return nn.Sequential(
        nn.Conv2d(n, m, 3, stride=2, padding=1, bias=False),
        nn.GroupNorm(8, m),
        nn.SiLU(),
    )


def outcome_loss(risks, outcomes):
    """Fit observed success and rank only comparisons resolved by simulation."""
    target = 1 - outcomes.float()
    risk_gap = risks[:, :, 0] - risks[:, :, 1]
    true_gap = target[:, :, 0] - target[:, :, 1]

    def rank(diff, sign):
        valid = (sign != 0).float()
        return (
            F.softplus(1 - diff * sign.sign()) * valid
        ).sum() / valid.sum().clamp_min(1)

    # The benefit of a reset may change between a good and a missed grasp.
    switch = rank(risk_gap[:, 1] - risk_gap[:, 0], true_gap[:, 1] - true_gap[:, 0])
    return (
        F.binary_cross_entropy_with_logits(risks, target)
        + rank(risk_gap, true_gap)
        + 0.5 * switch
    )


class Evidence(nn.Module):
    """The same wrist detector is used on each arm. A requested closure selects the wrist."""

    def __init__(self, head=True, *, language=False):
        super().__init__()
        self.wrist = nn.Sequential(
            conv(48, 64),
            conv(64, 96),
            nn.Flatten(),
            nn.Linear(96 * 2 * 3, 192),
            nn.LayerNorm(192),
        )
        if head:
            self.head = nn.Sequential(
                conv(48, 48),
                conv(48, 64),
                nn.Flatten(),
                nn.Linear(64 * 4 * 5, 96),
                nn.LayerNorm(96),
            )
        self.combine = mlp(192 + 96 * head, 384, 192)
        self.out = nn.LayerNorm(192)
        if language:
            # A text-conditioned query over all three views. Pair members share
            # the instruction; language alone cannot resolve a missed grasp.
            from .alignment import Query

            self.instruction = nn.Sequential(nn.Linear(4096, 192), nn.LayerNorm(192))
            self.patch = nn.Linear(48, 192)
            self.position = nn.Parameter(torch.randn(1, 120, 192) * 0.02)
            self.attend = nn.ModuleList([Query(), Query()])
            self.fuse = nn.LayerNorm(192)

    def forward(self, z, q, language=None):
        # Every negative/control pair uses the identical, two-bit query.
        active = (q[:, 6::7] < CLOSED).float()
        select = torch.where(active.sum(1, keepdim=True) > 0, active, 1.0)
        wrist = z[:, :, 16:].reshape(-1, 48, 8, 2, 10).permute(0, 3, 1, 2, 4)
        local = self.wrist(
            wrist.reshape(-1, 48, 8, 10).contiguous(memory_format=torch.channels_last)
        )
        wt = (select / select.sum(1, keepdim=True)).to(local.dtype)
        h = (local.reshape(-1, 2, 192) * wt[:, :, None]).sum(1)
        inputs = h
        if hasattr(self, "head"):
            global_view = self.head(
                z[:, :, :16].contiguous(memory_format=torch.channels_last)
            )
            inputs = torch.cat((h, global_view), 1)
        h = self.out(h + self.combine(inputs))
        if hasattr(self, "instruction"):
            if language is None:
                raise ValueError("Missing instruction for goal-conditioned evidence")
            query = (h + self.instruction(language).to(h.dtype))[:, None]
            grid = F.avg_pool2d(z, 2).flatten(2).transpose(1, 2)
            tokens = self.patch(grid) + self.position
            for layer in self.attend:
                query = layer(query, tokens)
            return self.fuse(query[:, 0])
        return h


class ContactWAM(nn.Module):
    """Predict a failed continuation and learn how to reset the grasp in joint space."""

    def __init__(self, stats, head=True, *, choices=False, language=False):
        super().__init__()
        self.cfg = Config()
        for k in ("q_mean", "q_std", "scale", "low", "high"):
            self.register_buffer(k, torch.tensor(stats[k], dtype=torch.float32))
        self.evidence = Evidence(head, language=language)
        self.language = language
        self.verify = mlp(192, 128, 1)
        self.world = mlp(192 + 8 * 14, 384, 192)
        if choices:
            self.branch = mlp(192 * 2 + 8 * 14, 384, 1)
        self.anchor = mlp(192 + 14, 384, 14)
        self.goal = mlp(14 * 3 + 3, 256, 192)
        self.intent = mlp(192 * 2, 384, 192)
        self.inverse = nn.Linear(192, 8 * 14)
        self.condition = mlp(192 * 3 + 14, 512, 384)
        self.noisy = nn.Linear(24 * 15, 384)
        self.flow = mlp(384, 768, 24 * (2 + 14))

    def outcome(self, h, q, commands):
        a = ((commands[:, :8] - q[:, None]) / self.scale).flatten(1)
        future = h + self.world(torch.cat([h, a.to(h.dtype)], 1))
        return (
            future,
            self.verify(h).flatten().float(),
            self.verify(future).flatten().float(),
        )

    def reference(self, h, q):
        estimate = self.anchor(torch.cat((h, (q - self.q_mean) / self.q_std), 1))
        return (q + estimate.float() * self.scale).clamp(self.low, self.high)

    def risk(self, h, q, actions, predicted=None):
        """Estimate failure under a particular continuation, given its first eight controls."""
        if predicted is None:
            predicted = self.outcome(h, q, actions)[0]
        relative = ((actions[:, :8] - q[:, None]) / self.scale).flatten(1)
        z = torch.cat([h, predicted, relative.to(h.dtype)], 1)
        return self.branch(z).flatten().float()

    def risks(self, z, choice):
        h = self.evidence(z[choice["z"]], choice["q"], choice.get("language"))
        actions = torch.cat([choice["nominal"], choice["correction"]])
        return self.risk(h.repeat(2, 1), choice["q"].repeat(2, 1), actions).chunk(2)

    def crossed_risks(self, z, choice):
        """Score both actions at each physical state. Neither branch receives labels."""
        q = choice["q"]
        ids = torch.stack((choice["intact"], choice["z"]), 1)
        text = choice["language"].repeat_interleave(2, 0) if self.language else None
        h = self.evidence(z[ids.flatten()], q.repeat_interleave(2, 0), text)
        u = torch.stack((choice["nominal"], choice["correction"]), 1)
        return self.risk(
            h.repeat_interleave(2, 0),
            q.repeat_interleave(4, 0),
            u.repeat(1, 2, 1, 1).flatten(0, 1),
        ).reshape(-1, 2, 2)

    def context(self, h, q, ref, origin, stage):
        diff = (ref - q) / self.scale
        phase = (stage[:, None] == torch.arange(3, device=q.device)).float()
        g = self.goal(
            torch.cat(
                (
                    diff,
                    (origin - q) / self.scale,
                    (q - self.q_mean) / self.q_std,
                    phase,
                ),
                1,
            )
        )
        wanted = self.intent(torch.cat([h, g.detach()], 1))
        ctx = self.condition(torch.cat([h, g, wanted, diff], 1))
        return ctx, diff, wanted

    def velocity(self, context, x, t):
        ctx, delta, _ = context
        latent = self.noisy(torch.cat((x, t), 2).flatten(1))
        out = self.flow(ctx + latent).float().reshape(-1, 24, 16)
        # Both arms share the movement basis. Residuals can depart from a line.
        basis = out[:, :, :2]
        coeff = torch.cat(
            (basis[:, :, :1].expand(-1, -1, 6), basis[:, :, 1:]), -1
        ).repeat(1, 1, 2)
        clean = coeff * delta[:, None] + out[:, :, 2:]
        return (clean - x) / (1 - t)

    def correction_loss(self, h, target, retry):
        q, ref = retry["q"], retry["ref"]
        ctx = self.context(h, q, ref, retry["origin"], retry["stage"])
        u = (retry["u"] - q[:, None]) / self.scale
        t, live = training_times(u, self.cfg.period)
        eps = torch.randn_like(u)
        v = self.velocity(ctx, torch.lerp(eps, u, t), t)
        err = ((1 - t) * (v - u + eps)).square().mean(-1)
        mask = live[:, :, 0].float()
        flow = (err * mask).sum() / mask.sum() + err[:, :8].mean()
        # The shared inverse operator must read both desired and observed changes.
        seen = self.intent(torch.cat([h, target.detach()], 1))
        wanted = ctx[2]
        truth = u[:, :8].flatten(1)
        read = (self.inverse(seen).float() - truth).square().mean(1)
        alignment = 1 - F.cosine_similarity(wanted.float(), seen.float())
        valid = retry["has_next"].float()
        intent = ((read + alignment) * valid).sum() / valid.sum().clamp_min(1)
        intent = intent + (self.inverse(wanted).float() - truth).square().mean()
        return flow, intent

    def forward(self, z, release, pair, keep, retry, autonomous=None, choice=None):
        b = len(pair["q"])
        pos, neg = z[pair["z"]].unbind(1)
        # A matched pair gets exactly the same random corruption.
        jitter = torch.randn_like(pos) * 0.06
        images = [pos + jitter, neg + jitter, z[keep["z"]], z[retry["z"]], release["z"]]
        q = [pair["q"], pair["q"], keep["q"], retry["q"], release["q"]]
        u = [pair["u"], pair["u"], keep["u"], retry["u"][:, :8], release["u"]]
        if autonomous is not None:
            images.append(z[autonomous["z"]])
            q.append(autonomous["q"])
            u.append(autonomous["u"])
        all_q = torch.cat(q)
        languages = None
        if self.language:
            groups = [pair, pair, keep, retry, release]
            if autonomous is not None:
                groups.append(autonomous)
            languages = torch.cat([d["language"] for d in groups])
        h = self.evidence(torch.cat(images), all_q, languages)
        future, p, after = self.outcome(h, all_q, torch.cat(u))
        sizes = [len(x) for x in images]

        def classification(logit):
            yes, no, native, _, ordinary, *rest = logit.split(sizes)
            # Release data provide retention, not object-lift truth.
            loss = (
                F.softplus(yes).mean()
                + F.softplus(-no).mean()
                + F.softplus(2 + yes - no).mean()
                + F.softplus(native).mean()
                + F.softplus(ordinary).mean()
            )
            if rest:
                loss = loss + F.binary_cross_entropy_with_logits(
                    rest[0], autonomous["bad"].float()
                )
            return loss

        guard = classification(p)
        hr = h.split(sizes)[3]
        with torch.no_grad():
            target = self.evidence(
                torch.cat(
                    [
                        z[pair["target"][:, 0]],
                        z[pair["target"][:, 1]],
                        z[retry["target"]],
                        release["future"],
                    ]
                ),
                torch.cat([pair["q"], pair["q"], retry["q"], release["q"]]),
                torch.cat(
                    [
                        pair["language"],
                        pair["language"],
                        retry["language"],
                        release["language"],
                    ]
                )
                if self.language
                else None,
            )
        trained = torch.cat([future[: 2 * b], *future.split(sizes)[3:5]])
        valid = torch.cat(
            [pair["has_next"].repeat(2), retry["has_next"], release["has_next"]]
        ).float()
        dyn = F.smooth_l1_loss(trained.float(), target.float(), reduction="none").mean(
            1
        )
        world = classification(after) + (dyn * valid).sum() / valid.sum().clamp_min(1)
        flow, intent = self.correction_loss(hr, target[2 * b : 2 * b + len(hr)], retry)
        ref = self.reference(h[b : 2 * b], pair["q"])
        anchor = ((ref - pair["ref"]) / self.scale).abs().mean()
        value = guard.new_zeros(())
        if choice is not None and "outcomes" in choice:
            estimates = self.crossed_risks(z, choice)
            value = outcome_loss(estimates, choice["outcomes"]) + classification(
                self.risk(h, all_q, torch.cat(u), future)
            )
        elif choice is not None:
            nominal, alt = self.risks(z, choice)
            won = choice["won"].float()
            # Failed attempts are negative examples for the alternative. They
            # cannot certify a preference without the control from that reset.
            rank = F.softplus(1 + alt - nominal) + F.softplus(-nominal)
            value = (
                (rank * won).sum() / won.sum().clamp_min(1)
                + F.binary_cross_entropy_with_logits(alt, 1 - won)
                + classification(self.risk(h, all_q, torch.cat(u), future))
            )
        total = guard + 0.5 * world + flow + 0.1 * intent + 0.15 * anchor + 0.25 * value
        metrics = torch.stack(
            [
                guard,
                world,
                flow,
                intent,
                anchor,
                value,
                (p.split(sizes)[4] > 0).float().mean(),
            ]
        )
        return total, metrics.detach()
