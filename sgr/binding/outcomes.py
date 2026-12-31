"""RoboTwin kinematics for spatial supervision."""

import os
from pathlib import Path

import numpy as np
import yaml


class Hands:
    """RoboTwin ALOHA forward kinematics for commanded targets, in the same robot frame."""

    def __init__(self):
        import pinocchio as pin

        folder = Path(os.environ["ROBOTWIN_ROOT"]) / "assets/embodiments/aloha-agilex"
        cfg = yaml.safe_load((folder / "config.yml").read_text())
        self.model = pin.buildModelFromUrdf(str(folder / cfg["urdf_path"]))
        self.data = self.model.createData()
        self.frames = [self.model.getFrameId(k) for k in cfg["move_group"]]
        self.joints = [
            self.model.joints[self.model.getJointId(n)].idx_q
            for arm in cfg["arm_joints_name"]
            for n in arm
        ]
        self.bias = (
            np.array(cfg["global_trans_matrix"])
            @ np.array(cfg["delta_matrix"])
            @ np.array([cfg["gripper_bias"], 0, 0])
        )
        self.pin = pin

    def __call__(self, command):
        q = self.pin.neutral(self.model)
        q[self.joints] = np.array(command).reshape(2, 7)[:, :6].ravel()
        self.pin.framesForwardKinematics(self.model, self.data, q)
        return np.stack([self.data.oMf[i].act(self.bias) for i in self.frames])
