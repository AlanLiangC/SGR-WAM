"""Every path calls the same policy step. No task ID, judge, or scripted controller."""

from contextlib import contextmanager

import numpy as np
import torch
from nomoswam.semantic.rt_wam import DTYPE, prefill
from torch.utils.checkpoint import checkpoint

from ..e2e.policy import Policy as Interface
from ..e2e.policy import noise
from .network import cached_velocity
from .solver import repeat_stages, stages_cache


def advance(model, cache, residual, previous, fresh, q):
    solver = model.solver
    cold = previous is None
    react = model.config["architecture"] == "react"

    def velocity(x, sigma):
        n = len(x) // len(q)
        inputs = (
            model.core,
            stages_cache(cache, n),
            x,
            sigma,
            repeat_stages(residual, n),
        )
        if torch.is_grad_enabled():
            return checkpoint(
                cached_velocity, *inputs, use_reentrant=False, preserve_rng_state=False
            )
        return cached_velocity(*inputs)

    hold = model.norm(q, "action") if cold and react else None
    prefix = (
        noise(q.device, model.config["seed"], 24).expand(len(q), -1, -1)
        if cold and react
        else None
    )
    return solver.advance(velocity, previous, fresh, hold, prefix)


def predict(model, b, previous, fresh):
    """Only the current observation, language and actual preceding 8 commands."""
    state = model.norm(b["q"], "state").to(DTYPE)
    z = b["video"][:, :, :1]
    cache = prefill(model.core, z, state, b["text"])
    r = model.semantic_context(b, state)["residual"]
    return advance(model, cache, r, previous, fresh, b["q"])


@contextmanager
def deterministic_context(model):
    # Keep gradients on the fork transition. Eliminate paired dropout and
    # history masking in both observations, then restore the phase exactly.
    trained = [module for module in model.modules() if module.training]
    model.eval()
    try:
        yield
    finally:
        for module in trained:
            module.training = True


@torch.no_grad()
def prefix(model, c, tr):
    first, ticks = c["first"], c["ticks"]
    state = None
    # Stop before the decision. Shorter chains keep their last *own* state.
    for j in range(int(ticks.max())):
        active = j < ticks
        now = first + torch.minimum(ticks - 1, ticks.new_tensor(j))
        prev = now - int(j > 0)
        b = {
            "video": tr["z"][now][:, :, None],
            "q": tr["q"][now],
            "text": c["text"],
            "language": c["language"],
            "past": tr["z"][prev],
            "past_q": tr["q"][prev],
            "past_u": tr["u"][prev] if j else tr["q"][now, None].expand(-1, 8, -1),
            "has_past": torch.full_like(active, j > 0),
        }
        fresh = noise(first.device, j * 8, 32).expand(len(first), -1, -1)
        new = predict(model, b, state, fresh)
        if state is None:
            state = new
        else:
            mask = active.view(-1, *([1] * (new.ndim - 1)))
            state = torch.where(mask, new, state)
    return state


def fork_inputs(c, tr):
    prev = c["first"] + c["ticks"] - 1
    z = torch.stack((c["intact"], c["z"]), 1).flatten(0, 1)
    shared = {
        "q": c["q"],
        "text": c["text"],
        "language": c["language"],
        "past": tr["z"][prev],
        "past_q": tr["q"][prev],
        "past_u": tr["u"][prev],
        "has_past": torch.ones_like(prev, dtype=torch.bool),
    }
    b = {k: v.repeat_interleave(2, 0) for k, v in shared.items()}
    b["video"] = z[:, :, None]
    fresh = torch.cat([noise(prev.device, i * 8, 32) for i in c["ticks"].tolist()])
    return b, fresh.repeat_interleave(2, 0)


def decide(model, c, tr):
    """A measured common prefix, then only the current RGB differs within each pair."""
    with deterministic_context(model):
        h = prefix(model, c, tr)
        b, eps = fork_inputs(c, tr)
        h = h.repeat_interleave(2, 0)
        # A OneFlow pair expands to 2 x 10 action rows. Bound the checkpoint
        # recomputation peak after Adam has allocated both FP32 moments. Keep
        # each pair together, then compute ONE globally normalized loss.
        width = 2 if model.config["architecture"] == "oneflow" else len(eps)
        predictions = []
        for i in range(0, len(eps), width):
            ix = slice(i, i + width)
            part = {key: value[ix] for key, value in b.items()}
            new = predict(model, part, h[ix], eps[ix])
            predictions.append(model.solver.endpoint(new))
        return torch.cat(predictions)


class Policy(Interface):
    def __init__(self, model, signature, text, *, ablate=False):
        super().__init__(
            model, "no_semantic" if ablate else "rolling", signature, text=text
        )
        self.ablate = ablate

    def proposal(self, z, state, q, event):
        cache = prefill(self.core, z[:, :, None], state, self.text)
        if self.ablate:
            r = z.new_zeros((len(q), 1, 1))
        else:
            sem = self.context(z, state, q)
            r = sem["residual"]
            event["risk"] = float(sem["fail"].sigmoid())
        cold = self.state is None
        fresh = noise(self.device, self.t, 32)
        self.state = advance(self.model, cache, r, self.state, fresh, q)
        event.update(cold=cold, **self.model.solver.counts(cold))
        x = self.model.solver.endpoint(self.state)
        u = self.model.codec.decode(x[0].float().cpu().numpy())
        if u.shape != (8, 14) or not np.isfinite(u).all():
            raise FloatingPointError("Invalid streamed control")
        return u
