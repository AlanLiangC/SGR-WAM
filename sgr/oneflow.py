"""Inference-only OneFlow adapter for the SGR-WAM common-clock expert.

The upstream Fast-WAM sampler owns alignment and reconstruction. We supply
the actual SGR velocity function, including its current semantic residual.
Use scripts/e2e_oneflow.sh to resolve the optional dependency.
"""

import numpy as np
from nomoswam.semantic.rt_wam import DTYPE, prefill
from oneflow_policy.backends.fastwam import BackendConfig, StreamingSampler
from oneflow_policy.core.alignment import couple_noise

from .e2e.policy import Policy, noise, uniform, uniform_velocity

HORIZON, ADVANCE, STAGES = 32, 8, 10


def expand_cache(cache, batch):
    """Only expand the observation batch. The 2D action attention mask is shared."""
    if batch == 1:
        return cache
    ctx, mask, keys, values, attn = cache

    def expand(x):
        return x.expand(batch, *x.shape[1:])

    return (
        expand(ctx),
        expand(mask),
        list(map(expand, keys)),
        list(map(expand, values)),
        attn,
    )


class OneFlowPolicy(Policy):
    """One stream per environment. The serial control uses the same shifted noise."""

    def __init__(self, model, signature, *, text=None, serial=False):
        super().__init__(model, "common", signature, text=text)
        self.serial = serial
        self.sampler = StreamingSampler(
            BackendConfig(
                steps=STAGES,
                advance=ADVANCE,
                active_horizon=HORIZON,
                active_dim=14,
                expected_model_dtype="bfloat16",
                protocol="robotwin50",
            )
        )
        self.scheduler = self.core.infer_action_scheduler
        self.times, self.deltas = self.scheduler.build_inference_schedule(
            num_inference_steps=STAGES, device=self.device, dtype=DTYPE
        )

    def reset(self, prompt):
        self.sampler.reset()
        self.source = None
        return super().reset(prompt)

    def proposal(self, z, state, q, event):
        cache = prefill(self.core, z[:, :, None], state, self.text)
        sem = self.context(z, state, q)
        event["risk"] = float(sem["fail"].sigmoid())
        residual = sem["residual"]
        fresh = noise(self.device, self.t, HORIZON).to(DTYPE)
        if self.serial:
            self.source = (
                fresh
                if self.source is None
                else couple_noise(self.source, fresh, ADVANCE, HORIZON, dtype=DTYPE)
            )
            x = uniform(self.core, cache, self.source, residual)
            event.update(
                cold=self.t == 0, action_forward_calls=STAGES, action_rows=STAGES
            )
        else:

            def velocity(actions, times):
                n = len(actions)
                return uniform_velocity(
                    self.core,
                    expand_cache(cache, n),
                    actions.to(DTYPE),
                    times.to(DTYPE),
                    residual.expand(n, -1, -1),
                )

            x = self.sampler.sample(
                fresh, self.times, self.deltas, velocity, self.scheduler
            )
            event.update(self.sampler.last_metrics)
        commands = self.model.codec.decode(x[0, :ADVANCE].float().cpu().numpy())
        if not np.isfinite(commands).all():
            raise FloatingPointError("Non-finite commands")
        # An affine update is not a single Euler step.
        event["euler_steps"] = STAGES if self.serial or event["cold"] else 0
        return commands
