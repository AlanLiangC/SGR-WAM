"""Optional experiment with an actual chunk policy. No simulator internals.

At the first short lift request a fresh SGR pick if evidence for carrying
is weak. The new pick begins with a scan, so the short-horizon retry score
fit for an in-place retry is deliberately not used in this transfer test.
"""

import numpy as np
import torch

from .demos import tip
from .motor import ARMS, action_dict, joints, wrist
from .policy import Policy


def flatten(action):
    return np.concatenate(
        [
            np.atleast_1d(action[hand + key])
            for hand in ARMS
            for key in ("_arm_joint_state", "_ee_joint_state")
        ]
    ).astype("f")


class FirstLift:
    def __init__(self, weights, enabled):
        self.sgr = Policy(weights) if weights else None
        self.enabled = enabled
        self.hand = None
        self.minimum = float("inf")
        self.last = None
        self.step = 0
        self.event = None
        self.switched = False
        self.frame = None

    def observe(self, obs):
        if self.step == 0:
            # Cache the robot's starting pose for a safe return, no task geometry.
            self.home = joints(obs)
        if self.event or self.last is None:
            return
        g = self.last.reshape(2, -1)[:, -1]
        if self.hand is None and g.min() < 0.3:
            self.hand = int(g.argmin())
        if self.hand is None or g[self.hand] >= 0.3:
            return
        z = float(tip(np.asarray(obs["state"][ARMS[self.hand] + "_ee_pose"]))[2])
        self.minimum = min(self.minimum, z)
        if z - self.minimum < 0.023:
            return
        self.frame = wrist(obs, self.hand)
        carry = None
        if self.sgr:
            carry = float(self.sgr.weights.world.predict(self.frame)[0])
        self.switched = self.enabled and carry < 0.5
        self.event = dict(
            step=self.step,
            hand=ARMS[self.hand],
            carry=carry,
            decision="rescan" if self.switched else "carry",
        )
        if self.switched:
            motor = self.sgr.motor
            motor.memory[0, 8:20] = torch.from_numpy(self.home)
            motor.memory[0, 0], motor.memory[0, 26] = 18, 1
            motor.retried = True
            # A full rescan costs 20 additional control ticks compared with
            # an in-place retry. Keep the original pace on contact phases.
            motor.transport_rate = 2.0
            self.origin = self.last.copy()
            initial = np.c_[self.home.reshape(2, -1), np.ones(2)].astype("f").ravel()
            self.view = initial + motor.net.look[0].detach().numpy()
            self.sgr.step = self.step + 20

    @torch.inference_mode()
    def act(self, obs, planned):
        if not self.switched:
            self.last = flatten(planned)
        else:
            elapsed = self.step - self.event["step"]
            if elapsed < 20:
                # Return to the active view continuously, opening the gripper.
                u = (elapsed + 1) / 20
                self.last = self.origin + (self.view - self.origin) * u * u * (3 - 2 * u)
            else:
                self.last = self.sgr.act(obs)
                # Compress the approach only. Preserve the contact and
                # verification phases and the same 300-step episode budget.
                m = self.sgr.motor
                if m.phase < 61:
                    m.memory[0, 0] += 1
        self.step += 1
        return action_dict(self.last)
