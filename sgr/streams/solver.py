"""Pure, batch-first stream transitions shared by training, validation and deployment.

A solver owns only the noise grid. The episode owns the buffer, including in
training. No history can be silently reused across environments or updates.
"""

import torch

from ..feedback import stair
from ..react import warm_start

BF16 = torch.bfloat16


def check_solver(c):
    name = c["architecture"]
    s = c["solver"]
    if "rolling_fraction" in c or "substeps" in c:
        raise ValueError("Legacy mixed clocks are forbidden")
    if name == "react" and s == {
        "clock": "staircase",
        "blocks": 4,
        "period": 8,
        "warmup": "hold",
    }:
        return
    if name == "oneflow" and s == {
        "clock": "uniform",
        "stages": 10,
        "period": 8,
        "protocol": "robotwin50",
        "revision": "bcadfd13a6b05ab6c759e7295cf60a998a9d0fed",
    }:
        return
    raise ValueError(f"Unexpected {name} protocol: {s}")


def repeat_stages(x, n):
    """Flattened N x B rows, stage-major. B=1 uses views of all cached K/V."""
    if n == 1:
        return x
    if len(x) == 1:
        return x.expand(n, *x.shape[1:])
    return x.repeat(n, *([1] * (x.ndim - 1)))


def stages_cache(cache, n):
    ctx, mask, keys, values, attn = cache
    if n == 1:
        return cache
    return (
        repeat_stages(ctx, n),
        repeat_stages(mask, n),
        [repeat_stages(k, n) for k in keys],
        [repeat_stages(v, n) for v in values],
        attn if attn.ndim == 2 else repeat_stages(attn, n),
    )


class Rolling:
    """REACT fixed staircase expressed as FastWAM noise levels, from one to zero."""

    def __init__(self, device):
        self.grid = torch.arange(1, 5, device=device).float() / 4

    def training_clock(self, ids):
        return self.grid.expand(len(ids), -1)

    def advance(self, velocity, previous, fresh, hold, prefix):
        levels = self.grid.expand(len(fresh), -1)

        def update(x):
            return x - 0.25 * velocity(x.to(BF16), levels).float()

        if previous is None:
            return warm_start(hold, fresh, prefix, update)
        if previous.shape != fresh.shape:
            raise ValueError("Invalid REACT state")
        return update(stair.shift(previous, fresh[:, -8:]))

    @staticmethod
    def endpoint(state):
        return state[:, :8]

    @staticmethod
    def counts(cold):
        calls = 4 if cold else 1
        return dict(action_forward_calls=calls, action_rows=calls, euler_steps=calls)


class OneFlow:
    """Use upstream differentiable primitives with an explicit N x B stage order."""

    def __init__(self, scheduler, device):
        from oneflow_policy.backends.fastwam import action_sigma_grid
        from oneflow_policy.core.scan import AffineScan

        self.scheduler = scheduler
        self.times, self.deltas = scheduler.build_inference_schedule(
            num_inference_steps=10, device=device, dtype=BF16
        )
        self.grid = action_sigma_grid(
            self.times, self.deltas, scheduler, protocol="robotwin50"
        )
        if (
            scheduler.num_train_timesteps != 1000
            or self.grid.shape != (11,)
            or not (
                self.grid[0] == 1
                and self.grid[-1] == 0
                and (self.grid[1:] < self.grid[:-1]).all()
                and torch.allclose(
                    self.grid.diff(), self.deltas.float(), atol=torch.finfo(BF16).eps
                )
            )
        ):
            raise ValueError("FastWAM time grid mismatch")
        self.scan = AffineScan(self.grid, dtype=torch.float32)

    def training_clock(self, ids):
        return self.grid[:-1][ids, None]

    def advance(self, velocity, previous, fresh, hold=None, prefix=None):
        from oneflow_policy.backends.fastwam import StreamingSampler
        from oneflow_policy.core.alignment import align_trajectory
        from oneflow_policy.samplers.oneflow import update_trajectory

        source = fresh.to(BF16)
        n, b = len(self.times), len(source)

        def predict(x, t):
            return velocity(x.to(BF16), t.float()[:, None] / 1000).to(BF16)

        if previous is None:
            nodes = StreamingSampler.sequential(
                source, self.times, self.deltas, predict, self.scheduler
            )
        else:
            if previous.shape != (b, n + 1, 32, 14):
                raise ValueError("Invalid OneFlow state")
            remaining, _, _ = self.scan.tensors(source)
            rows = align_trajectory(
                previous.transpose(0, 1),
                source,
                remaining,
                8,
                32,
                dtype=torch.float32,
                check_remaining=False,
            )
            speeds = predict(
                rows[:-1].flatten(0, 1), self.times.repeat_interleave(b)
            ).unflatten(0, (n, b))
            nodes = update_trajectory(
                self.scan, rows, speeds, "affine", velocity_sign=-1
            )
        return nodes.transpose(0, 1)

    @staticmethod
    def endpoint(state):
        return state[:, -1, :8]

    @staticmethod
    def counts(cold):
        return dict(
            action_forward_calls=10 if cold else 1,
            action_rows=10,
            euler_steps=10 if cold else 0,
        )


def solver(c, core):
    check_solver(c)
    if c["architecture"] == "react":
        return Rolling(core.device)
    return OneFlow(core.infer_action_scheduler, core.device)
