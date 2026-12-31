"""Flow-time helpers for the contact prior."""

import torch


def staircase(tick, blocks, period):
    """tick=0..K-1 bootstraps the staircase; later ticks keep its full shape."""
    j = torch.arange(blocks, device=tick.device)
    levels = tick[:, None].clamp_max(blocks - 1) - j
    times = levels.clamp_min(0).float() / blocks
    return (
        times.repeat_interleave(period, 1).unsqueeze(-1),
        (levels >= 0).repeat_interleave(period, 1).unsqueeze(-1),
    )


def training_times(x, period):
    blocks = x.shape[1] // period
    # Include all cold-start prefixes as well as the steady staircase.
    tick = torch.randint(0, 4 * blocks, (len(x),), device=x.device)
    return staircase(tick, blocks, period)
