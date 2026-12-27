"""SGR-WAM inference. Only camera images and the robot state cross this boundary."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .motor import Motor, load_motor, wrist
from .world import OutcomeModel


def decide(carry, retry, used=False):
    """Take the first feasible option, with at most one retry in 300 steps."""
    if carry >= 0.5:
        return "carry"
    if not used and retry >= 0.5:
        return "retry"
    return "hold"


@dataclass(frozen=True)
class Weights:
    decoder: object
    world: object

    @classmethod
    def load(cls, checkpoint):
        checkpoint = Path(checkpoint)
        return cls(load_motor(checkpoint), OutcomeModel.load(checkpoint))


class Policy:
    """One instance for each live environment. Model weights are shared."""

    def __init__(self, weights, mode="world"):
        if mode not in ("world", "open", "probe", "always"):
            raise ValueError(f"invalid mode: {mode}")
        self.weights, self.mode = weights, mode
        self.reset()

    def reset(self):
        self.motor = Motor(self.weights.decoder)
        self.step = 0
        self.decisions = []
        self.hold = None
        self.last = None

    def act(self, obs):
        m = self.motor
        if self.hold is None and m.phase == m.boundary:
            carry, retry = self.weights.world.predict(wrist(obs, m.hand))
            if not np.isfinite([carry, retry]).all():
                raise ValueError("Invalid semantic scores")
            if self.mode == "open":
                decision = "carry"
            elif self.mode == "always":
                decision = "carry" if m.retried else "retry"
            elif self.mode == "probe" and not m.retried:
                decision = "carry" if carry >= 0.5 else "retry"
            else:
                decision = decide(carry, retry, m.retried)
            self.decisions.append(
                dict(
                    step=self.step,
                    attempt=1 + int(m.retried),
                    hand=("left", "right")[m.hand],
                    relay=m.relay,
                    carry=float(carry),
                    retry=float(retry),
                    decision=decision,
                )
            )
            if decision == "retry":
                m.retry()
            elif decision == "hold":
                self.hold = self.last.copy()
        self.step += 1
        self.last = m.act(obs) if self.hold is None else self.hold
        if not np.isfinite(self.last).all():
            raise ValueError("Invalid motor command")
        return self.last.copy()
