"""Evaluate teacher observations with the learned stream state carried continuously."""

import torch
import torch.distributed as dist

from ..e2e.data import order, select
from ..e2e.decision import diagnostics, preference, summary
from ..e2e.policy import noise
from .policy import decide, deterministic_context, predict


def absolute_error(model, b, state):
    truth = model.norm(b["u"][:, :8], "action")
    pred = model.solver.endpoint(state).float()
    valid = torch.arange(8, device=truth.device) < b["length"][:, None]
    return ((pred - truth).abs().mean(2) * valid).sum(1) / valid.sum(1)


def ordinary(model, data, targets):
    """From each true episode boundary until a fixed, fully rolled validation window."""
    start = data.origin[targets]
    ends = targets - start
    device = model.core.device
    state = None
    row = torch.zeros(len(targets), device=device)
    for j in range(int(ends.max()) + 1):
        # Completed rows are ignored. Keep their indices clamped to their own episode.
        ix = torch.minimum(start + j, targets)
        b = data.demos(ix, torch.zeros_like(ix), device)
        state = predict(
            model, b, state, noise(device, 8 * j, 32).expand(len(ix), -1, -1)
        )
        row = torch.where((ends == j).to(device), absolute_error(model, b, state), row)
    return row.sum()


def retries(model, data, ids):
    """The archive starts at the reset. Report that first tick separately from carry."""
    device = model.core.device
    state = None
    sums = []
    for j in range(3):
        b = data.resets_batch("val", "retry", ids + j, device)
        state = predict(
            model, b, state, noise(device, 8 * j, 32).expand(len(ids), -1, -1)
        )
        sums.append(absolute_error(model, b, state).sum())
    return torch.stack(sums)


@torch.inference_mode()
def validate(model, data):
    with deterministic_context(model):
        return measurements(model, data)


def measurements(model, data):
    device, c = model.core.device, model.config
    n, micro = c["validation_per_rank"], c["micro"]
    indices = data.segments[order(len(data.segments), n, c["seed"] + data.rank)]
    indices = indices[(indices - data.origin[indices]).argsort()]
    normal = torch.stack([ordinary(model, data, x) for x in indices.split(micro)]).sum()
    retry = data.resets["val/retry"]
    m = len(retry["q"])
    if not torch.equal(retry["stage"], torch.arange(m) % 3):
        raise ValueError("Discontinuous recovery chains")
    starts = torch.arange(data.rank * 3, m, data.world * 3)
    recovery = torch.stack([retries(model, data, x) for x in starts.split(micro)]).sum(
        0
    )
    pairs = {}
    for name in ("pair", "choice"):
        k = len(data.resets["val/" + name]["q"])
        pairs[name] = data.pairs(
            "val", name, torch.arange(data.rank, k, data.world), device
        )
    _, scores, branch, _ = model.paired(pairs)
    outcomes = []
    for ix in torch.arange(len(pairs["choice"]["q"]), device=device).split(2):
        c = select(pairs["choice"], ix)
        pred = decide(model, c, data.tracks)
        outcomes.append(diagnostics(*preference(model, c, pred)))
    decisions = torch.stack(outcomes).sum(0)
    good, bad = scores.unbind(1)
    clear = pairs["pair"]["clear"]
    hits = ((good < 0) & (bad >= 0) & clear).sum()
    right = ((branch < 0) == pairs["choice"]["outcomes"]).sum()
    stats = torch.stack(
        [
            normal,
            normal.new_tensor(n),
            *recovery,
            normal.new_tensor(len(starts)),
            hits,
            clear.sum(),
            right,
            normal.new_tensor(branch.numel()),
        ]
    ).float()
    if data.world > 1:
        dist.all_reduce(stats)
        dist.all_reduce(decisions)
    if not torch.isfinite(stats).all() or not torch.isfinite(decisions).all():
        raise FloatingPointError("Nonfinite validation")
    a, an, x, y, z, r, h, k, t, total = stats.tolist()
    if (
        an != n * data.world
        or 3 * r != m
        or decisions[9] != len(data.resets["val/choice"]["q"])
    ):
        raise ValueError("Incomplete validation")
    return {
        "action": a / an,
        "n": int(an),
        "retry": (x + y + z) / (3 * r),
        "retry_n": int(3 * r),
        "retry_reset": x / r,
        "retry_warm": (y + z) / (2 * r),
        "pair": h / k,
        "pair_hit": int(h),
        "pair_n": int(k),
        "outcome": t / total,
        "outcome_n": int(total),
        "decision": summary(decisions),
    }
