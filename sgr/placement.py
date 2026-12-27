"""Optional second use of the same frozen wrist encoder, just before release."""

import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .motor import ARMS, wrist
from .policy import Policy

OFFSETS_MM = (0, -1, 1)
PHASE = 228


def load_head(directory):
    linear = torch.nn.Linear(1024, len(OFFSETS_MM))
    linear.load_state_dict(load_file(Path(directory) / "place.safetensors"))
    return linear.eval().requires_grad_(False)


def adjust(motor, index):
    """Add one action to the decoder's existing planar offset, in predicted slot coordinates."""
    distance = OFFSETS_MM[index] / 1000
    angle = float(motor.memory[0, 6])
    side = 1 if motor.memory[0, 4] > 0 else -1
    motor.memory[0, 23] -= side * distance * math.sin(angle)
    motor.memory[0, 24] += side * distance * math.cos(angle)


class Placement(Policy):
    def __init__(self, weights, head, fixed=None):
        if fixed is None and head is None:
            raise ValueError("Provide a trained head or a preassigned action")
        if fixed is not None and fixed not in range(len(OFFSETS_MM)):
            raise ValueError("Unknown placement action")
        self.head, self.fixed = head, fixed
        super().__init__(weights)

    def reset(self):
        super().reset()
        self.placement = self.frame = None

    def due(self):
        return (
            self.hold is None
            and self.placement is None
            and self.motor.phase >= PHASE + 16 * int(self.motor.relay)
        )

    @torch.inference_mode()
    def act(self, obs):
        if self.due():
            # After a relay the receiving arm is the one nearest the bank.
            hand = int(self.motor.memory[0, 4] > 0)
            self.frame = wrist(obs, hand)
            scores = None
            if self.head is not None:
                x = self.weights.world.encode(torch.from_numpy(self.frame[None]))
                scores = self.head(x).sigmoid()[0].tolist()
                if not np.isfinite(scores).all():
                    raise ValueError("Invalid placement prediction")
            selected = int(np.argmax(scores)) if self.fixed is None else self.fixed
            self.placement = dict(
                step=self.step,
                phase=self.motor.phase,
                hand=ARMS[hand],
                scores=scores,
                choice=selected,
                offset_mm=OFFSETS_MM[selected],
            )
            adjust(self.motor, selected)
        return super().act(obs)
