"""Shared, frozen RoboDojo motor primitives. No access to simulator state."""

import os
from copy import copy
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .actor import ContactActor, ContactEncoder

ROOT = Path(os.environ.get("DOJO_ROOT", Path(__file__).resolve().parents[2] / "RoboDojo_AL"))
ARMS = ("left", "right")
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


def load_motor(checkpoint=None):
    from web.adaptive.model import Adaptive

    # Load the *base* class, which has no retry logic, clock reset or color gate.
    decoder = Adaptive().eval()
    weights = load_file(ROOT / "checkpoints/Adaptive/model.safetensors")
    decoder.load_state_dict({k: weights[k] for k in decoder.state_dict()})
    if checkpoint is not None:
        decoder.head = ContactEncoder(ContactActor.load(Path(checkpoint)))
    return decoder.eval().requires_grad_(False)


def images(obs):
    return [np.asarray(obs["vision"][cam]["color"])[..., :3] for cam in CAMERAS]


def wrist(obs, hand):
    return obs["vision"][CAMERAS[hand + 1]]["color"][144:400, 192:448, :3].copy()


def joints(obs):
    return np.concatenate([obs["state"][a + "_arm_joint_state"] for a in ARMS]).astype(np.float32)


def action_dict(command):
    action = {}
    for name, row in zip(ARMS, command.reshape(2, -1), strict=True):
        action[name + "_arm_joint_state"] = row[:-1].copy()
        action[name + "_ee_joint_state"] = row[-1:].copy()
    return action


class _InactiveEncoder(torch.nn.Module):
    """Only for steps where the frozen decoder multiplies these features by zero."""

    def __init__(self, width):
        super().__init__()
        self.width = width

    def forward(self, *args):
        return torch.zeros(1, self.width)


def skip_vision(decoder):
    cheap = copy(decoder)
    cheap._modules = decoder._modules.copy()
    cheap.head = _InactiveEncoder(7)
    cheap.wrist = _InactiveEncoder(6)
    return cheap


class Motor:
    def __init__(self, decoder):
        self.net = decoder
        self.motion_only = skip_vision(decoder)
        self.memory = torch.zeros(1, decoder.memory)
        self.retried = False
        self.transport_rate = 1.5

    @property
    def phase(self):
        return float(self.memory[0, 0])

    @property
    def relay(self):
        return bool(self.memory[0, 27] > 0.5)

    @property
    def hand(self):
        return int(bool(self.memory[0, 4] > 0) ^ self.relay)

    @property
    def boundary(self):
        # End of a short probing lift, before lateral movement.
        return 98 if self.relay else 104

    @torch.inference_mode()
    def retry(self):
        self.memory[0, 0] = 61
        self.memory[0, 20:23] = 0  # discard the previous grasp correction
        self.retried = True

    @torch.inference_mode()
    def act(self, obs):
        t = self.phase
        # In the frozen primitive, the head updates only on the initial scan.
        # Wrist corrections are impulses at nominal local times 64 and 213.
        tick = t - 16 * float(self.memory[0, 27]) * min(1.0, max(0.0, (t - 100) / 40))
        active = t in (0, 18) or abs(tick - 64) < 1 or abs(tick - 213) < 1
        if active:
            imgs = [torch.from_numpy(np.array(im[None], copy=True, order="C")) for im in images(obs)]
            # The trained actor uses a single unobstructed view at step 18.
            # A zero validity at step 0 asks the existing decoder to look.
            scan = t == 0 and isinstance(self.net.head, ContactEncoder)
            net = self.motion_only if scan else self.net
            command, memory = net(*imgs, torch.from_numpy(joints(obs)[None]), self.memory)
        else:
            dummy = torch.zeros(1, 1, 1, 1).expand(1, 480, 640, 3)
            command, memory = self.motion_only(dummy, dummy, dummy, self.memory[:, 8:20], self.memory)
        # Reuse the local decoder's rescheduling to fit one retry into 300 steps.
        if self.retried:
            if 61 <= t < 63:
                command[0].view(2, -1)[self.hand, -1] -= 0.35 * (63 - t) / 3
            if (105 <= t < 153 or 171 <= t < 225 or 267 <= t < 297) and not (
                self.relay and 129 <= t < 147
            ):
                memory[0, 0] += self.transport_rate - 1.0
        self.memory = memory.clone()
        return command[0].numpy().copy()
