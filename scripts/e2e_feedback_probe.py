"""Separate the two gripper dimensions from arm movement in the fork metrics."""

import torch


from sgr.e2e.decision import alternatives, preference


def separated(model, c, x):
    """Recompute the official preference without the jaws and without the arms."""
    left, right, pred, sign = alternatives(model, c, x)
    score, _ = preference(model, c, x)
    delta = right - left

    # Two arms, each with six joints and one gripper target.
    def reduce(t):
        t = t.unflatten(-1, (2, 7)).sum((-3, -2))
        return torch.stack((t[..., :6].sum(-1), t[..., 6]), -1)

    gap = reduce(delta.square())
    restricted = reduce((2 * pred - left - right) * delta) / gap.clamp_min(1e-5)
    return (
        torch.cat((score[..., None], restricted), -1),
        sign,
        (gap[..., 1] / gap.sum(-1)).flatten(),
    )
