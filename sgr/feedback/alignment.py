"""Image-grounded effect queries condition the action DiT at each rolling update."""

import torch
from torch import nn
from torch.nn import functional as F

from ..large.model import mlp
from . import stair


class Query(nn.Module):
    """Four text-conditioned effects attend to the current visual tokens."""

    def __init__(self, d=192):
        super().__init__()
        self.q = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.kv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d))
        self.out = nn.Linear(d, d)
        self.ff = mlp(d, 2 * d, d)

    def forward(self, query, context, mask=None):
        b, n, d = query.shape
        q = self.q(query).view(b, n, 3, 64).transpose(1, 2)
        k, v = self.kv(context).view(b, -1, 2, 3, 64).permute(2, 0, 3, 1, 4).unbind()
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = query + self.out(y.transpose(1, 2).reshape(b, n, d))
        return out + self.ff(out)


class Goals(nn.Module):
    """Represent subgoals as effects at ordered horizons. No task id or elapsed time."""

    def __init__(self):
        super().__init__()
        self.language = nn.Linear(4096, 192)
        self.slots = nn.Parameter(torch.randn(1, stair.BLOCKS, 192) * 0.02)
        self.read = Query()
        self.position = nn.Parameter(torch.randn(1, 480, 192) * 0.02)
        self.patch = nn.Linear(48, 192)
        self.attend = nn.ModuleList([Query(), Query()])
        self.state = nn.Linear(14, 192, bias=False)
        self.goal = mlp(192, 384, 192)
        self.intent = mlp(384, 384, 192)
        self.inverse = mlp(192, 384, 112)
        self.inject = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 1024, bias=False))
        # Initializing to zero preserves release predictions for a uniform clock.
        nn.init.zeros_(self.inject[-1].weight)

    def instruction(self, text):
        mask = text.ne(0).any(-1)[:, None, None, :]
        return self.read(
            self.slots.expand(len(text), -1, -1), self.language(text), mask
        )

    def forward(self, instruction, z, h, state):
        h = h[:, None].expand(-1, stair.BLOCKS, -1)
        pose = self.state(state)
        if self.training:
            pose = pose * (torch.rand(len(h), 1, device=h.device) >= 0.4)
        query = instruction + h + pose[:, None]
        image = self.patch(z.flatten(2).transpose(1, 2)) + self.position
        for layer in self.attend:
            query = layer(query, image)
        g = h + self.goal(query)
        desired = self.intent(torch.cat((h, g.detach()), -1))
        extra = self.inject(torch.cat([desired, g], -1))
        return extra.repeat_interleave(stair.PERIOD, 1), g, desired

    def loss(self, h, goal, desired, target, action, mask):
        now = h[:, None].expand_as(goal)
        observed = self.intent(torch.cat((now, target.detach()), -1))
        truth = action.reshape(len(h), 4, 112)
        rec = (self.inverse(observed).float() - truth).square().mean(-1)
        predict = (self.inverse(desired).float() - truth).square().mean(-1)
        align = 1 - F.cosine_similarity(observed.float(), desired.float(), dim=-1)
        loss = (rec + predict + align) * mask
        g = F.smooth_l1_loss(goal.float(), target.float(), reduction="none").mean(-1)
        denom = mask.sum().clamp_min(1)
        return loss.sum() / denom, (g * mask).sum() / denom


class Align(nn.Module):
    """Tune the denoiser and goals with an independently trained contact teacher."""

    def __init__(self, core, cfg, codec):
        super().__init__()
        from nomoswam.semantic.rt_wam import adapt

        self.policy = adapt(core, cfg)
        self.goals = Goals().to(next(core.parameters()).device)
        self.cfg = cfg
        scale, offset = codec.action
        self.register_buffer(
            "scale", torch.tensor(scale, device=next(core.parameters()).device)
        )
        self.register_buffer(
            "offset", torch.tensor(offset, device=next(core.parameters()).device)
        )

    def absolute(self, x):
        return (x.float() - self.offset) / self.scale

    def forward(self, core, teacher, batch):
        from nomoswam.semantic.rt_wam import prefill

        z, q, state, text = (batch[k] for k in ("z", "q", "state", "text"))
        u, valid, mask = (batch[k] for k in ("u", "valid", "has_next"))
        cache = prefill(core, z[:, :, None], state, text)
        sigma, live = stair.sample_times(u, self.cfg["steps"])
        s = stair.expand(sigma)
        eps = torch.randn_like(u)
        x = torch.lerp(u, eps, s)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            with torch.no_grad():
                h = teacher.evidence(z, q)
                future = teacher.evidence(
                    batch["future"].flatten(0, 1), q.repeat_interleave(4, 0)
                )
                target = future.unflatten(0, (len(q), 4))
            residual, g, desired = self.goals(self.goals.instruction(text), z, h, state)
            actions = (self.absolute(u) - q[:, None]) / teacher.scale
            intent, goal = self.goals.loss(h, g, desired, target, actions, mask)
        v = stair.velocity(core, cache, x.to(z.dtype), sigma, residual).float()
        w = core.train_action_scheduler.training_weight(sigma * 1000).clamp_min(0.1)
        w = stair.expand(w * live).squeeze(-1) * valid
        fm = ((v - (eps - u)).square().mean(-1) * w).sum() / w.sum().clamp_min(1)
        # Keep this forward differentiable w.r.t. proposed actions even though
        # the outcome predictor is fixed. It only sees the current state.
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            estimate = self.absolute(x[:, :8] - s[:, :8] * v[:, :8])
            pred, _, _ = teacher.outcome(h, q, estimate)
            dyn = F.smooth_l1_loss(
                pred.float(), target[:, 0].float(), reduction="none"
            ).mean(1)
            effect = (dyn * mask[:, 0]).sum() / mask[:, 0].sum().clamp_min(1)
        loss = fm + self.cfg["iso"] * (intent + goal) + self.cfg["effect"] * effect
        metrics = torch.stack((loss, fm, intent, goal, effect))
        return loss, metrics
