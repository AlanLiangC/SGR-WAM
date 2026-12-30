"""REACT Appendix C.4 warm-up adapted to SGR's normalized absolute actions."""

import torch

from .feedback import stair


def warm_start(hold, source, prefix_noise, update):
    """Run K-1 discarded updates and the first emitted update on one observation.

    Use separate randomness only for the discarded prefix. The K blocks that
    will eventually be executed start with the same noise as in the old policy.
    'update' must advance all blocks one stage on the fixed staircase.
    """
    b, n, d = source.shape
    p = stair.PERIOD
    if n != stair.LENGTH or hold.shape != (b, d) or prefix_noise.shape != (b, n - p, d):
        raise ValueError("Expected a reset pose and two disjoint noise sequences")
    tau = torch.arange(1, stair.BLOCKS + 1, device=source.device) / stair.BLOCKS
    tau = stair.expand(tau[None])
    eps = torch.cat((prefix_noise, source[:, :p]), dim=1)
    x = update((1 - tau) * hold[:, None] + tau * eps)
    for tail in source[:, p:].split(p, dim=1):
        x = update(stair.shift(x, tail))
    return x
