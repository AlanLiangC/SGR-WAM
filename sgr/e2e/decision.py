"""Action preference training and diagnostics with identical noise and joint targets."""

import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..feedback import stair


def context(model, choice):
    from nomoswam.semantic.rt_wam import DTYPE, prefill

    n = len(choice["q"])
    q = choice["q"].repeat_interleave(2, 0)
    z = torch.stack((choice["intact"], choice["z"]), 1).flatten(0, 1)
    text = choice["text"].repeat_interleave(2, 0)
    state = model.norm(q, "state").to(DTYPE)
    b = {
        "video": z[:, :, None],
        "q": q,
        "text": text,
        "language": choice["language"].repeat_interleave(2, 0),
        "past": z,
        "past_q": q,
        "past_u": q[:, None].expand(-1, 8, -1),
        "has_past": torch.zeros(n * 2, dtype=torch.bool, device=q.device),
    }
    # A pair must share every nonvisual input, including the proprioception
    # query mask. Disable query dropout here without disabling gradients.
    goals = model.semantic.goals
    training = goals.training
    goals.eval()
    try:
        residual = model.semantic_context(b, state)["residual"]
    finally:
        goals.train(training)
    cache = prefill(model.core, z[:, :, None], state, text)
    eps = torch.randn(n, 32, 14, device=q.device).repeat_interleave(2, 0)
    return cache, residual, eps


def alternatives(model, choice, x):
    left = model.norm(choice["nominal"], "action")[:, None]
    right = model.norm(choice["correction"], "action")[:, None]
    pred = x[:, :8].float().unflatten(0, (-1, 2))
    success = choice["outcomes"].float()
    sign = success[:, :, 1] - success[:, :, 0]
    return left, right, pred, sign


def preference(model, choice, x):
    # Project onto the line from continuation (-1) to retry (+1).
    left, right, pred, sign = alternatives(model, choice, x)
    contrast = right - left
    gap = contrast.square().sum((-1, -2)).clamp_min(1.0e-5)
    score = ((2 * pred - left - right) * contrast).sum((-1, -2)) / gap
    return score, sign


def preference_loss(error, sign, world=1):
    resolved = sign.ne(0).float()
    error = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none")
    # A rank can have zero to four resolved states. Divide by the global
    # count and undo the world mean applied by the sharded optimizer.
    count = resolved.sum()
    if world > 1:
        dist.all_reduce(count)
    return (error * resolved).sum() * world / count.clamp_min(1)


def command_loss(model, choice, x, world=1):
    # Projection alone leaves orthogonal motion unconstrained. Fit the full
    # action scaled by the contrast in this scene.
    left, right, pred, sign = alternatives(model, choice, x)
    target = torch.where(sign[:, :, None, None] > 0, right, left)
    gap = torch.linalg.vector_norm(right - left, dim=(-1, -2)).clamp_min(1.0e-3)
    error = 2 * torch.linalg.vector_norm(pred - target, dim=(-1, -2)) / gap
    return preference_loss(error, sign, world)


def decision_loss(model, choice, world=1):
    """Train the cold rolling prediction, not only a detached outcome classifier.

    Both images use exactly the same initial noise. The two measured alternatives
    and their success bits are read only after the denoiser has emitted a command.
    """
    from nomoswam.semantic.rt_wam import DTYPE

    cache, residual, x = context(model, choice)
    steps = model.config["substeps"]
    for i, j in stair.ticks(True, steps):
        sigma, live = stair.clock(
            x.new_full((len(x),), i), x.new_full((len(x),), j), steps
        )
        v = checkpoint(
            stair.velocity,
            model.core,
            cache,
            x.to(DTYPE),
            sigma,
            residual,
            use_reentrant=False,
            preserve_rng_state=False,
        )
        x = stair.advance(x, v, live, steps)
    return command_loss(model, choice, x, world)


def diagnostics(score, sign):
    resolved = sign.ne(0)
    pair = sign[:, 0] * sign[:, 1] < 0
    correct = score * sign > 0
    return torch.stack(
        [
            (correct & resolved).sum(),
            resolved.sum(),
            (correct.all(1) & pair).sum(),
            pair.sum(),
            (correct & (sign == 1)).sum(),
            (sign == 1).sum(),
            (correct & (sign == -1)).sum(),
            (sign == -1).sum(),
            ((score[:, 1] - score[:, 0]) > 0).sum(),
            score.new_tensor(len(score)),
            (score[:, 1] - score[:, 0]).sum(),
        ]
    ).float()


@torch.no_grad()
def decide(model, choice):
    from ..feedback.rolling import denoise
    from .policy import uniform

    cache, residual, eps = context(model, choice)
    rolling = denoise(
        model.core, (cache, residual), eps, model.config["substeps"], True
    )
    common = uniform(model.core, cache, eps, residual)
    return torch.stack(
        [diagnostics(*preference(model, choice, x)) for x in (rolling, common)]
    )


def summary(row):
    correct, n, cross, m, miss, p, keep, q, larger, b, delta = row.tolist()
    return {
        "choice_hits": int(correct),
        "choice_n": int(n),
        "opposite_hits": int(cross),
        "opposite_n": int(m),
        "retry_hits": int(miss),
        "retry_n": int(p),
        "keep_hits": int(keep),
        "keep_n": int(q),
        "increased": int(larger),
        "pairs": int(b),
        "mean_shift": delta / b,
    }
