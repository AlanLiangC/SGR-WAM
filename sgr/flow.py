"""Flow time increases from noise (0) to clean command (1)."""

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


def rebase(x, t, q_old, q_new, scale):
    # x=(1-t)*eps+t*(command-q_old)/scale. Only the signal part moves.
    return x + t * ((q_old - q_new) / scale)[:, None]


class RollingBuffer:
    """Keep the unfinished latent suffix; advance every live block one Euler step."""

    def __init__(self, net, generator, noise_scale):
        self.net, self.generator, self.noise_scale = net, generator, noise_scale
        self.r = net.cfg.period
        self.k = net.cfg.horizon // self.r
        self.x = self.origin = None
        self.steps = 0

    def noise(self, q, length):
        return self.noise_scale * torch.randn(
            len(q), length, q.shape[-1], device=q.device, generator=self.generator
        )

    def update(self, context, q):
        first = self.x is None
        if first:
            self.x = self.noise(q, self.k * self.r)
        else:
            self.x = torch.cat((self.x[:, self.r :], self.noise(q, self.r)), 1)
        self.steps = 0
        for tick in range(0 if first else self.k - 1, self.k):
            t, mask = staircase(q.new_full((len(q),), tick), self.k, self.r)
            if not first:
                self.x = rebase(self.x, t, self.origin, q, self.net.scale)
            v = self.net.velocity(context, self.x, t)
            self.x = torch.where(mask, self.x + v / self.k, self.x)
            self.steps += 1
        self.origin = q.clone()
        return self.x[:, : self.r]
