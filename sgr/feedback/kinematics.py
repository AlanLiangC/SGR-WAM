"""Forward kinematics for the qpos controller. No simulation or scene objects are queried."""

import os
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml


class Grippers:
    def __init__(self):
        from scipy.spatial.transform import Rotation

        folder = Path(os.environ["ROBOTWIN_ROOT"]) / "assets/embodiments/aloha-agilex"
        cfg = yaml.safe_load((folder / "config.yml").read_text())
        joints = ET.parse(folder / cfg["urdf_path"]).findall("joint")
        parents = {j.find("child").get("link"): j for j in joints}
        self.paths = []
        self.bias = (
            np.array(cfg["global_trans_matrix"])
            @ np.array(cfg["delta_matrix"])
            @ np.array([cfg["gripper_bias"], 0, 0])
        )
        for arm, (tip, names) in enumerate(
            zip(cfg["move_group"], cfg["arm_joints_name"], strict=True)
        ):
            chain = []
            while tip in parents:
                j = parents[tip]
                tip = j.find("parent").get("link")
                origin = j.find("origin")
                start = np.fromstring(origin.get("xyz"), sep=" ")
                matrix = Rotation.from_euler(
                    "xyz", np.fromstring(origin.get("rpy"), sep=" ")
                ).as_matrix()
                axis = None
                if j.get("type") != "fixed":
                    if j.get("type") != "revolute":
                        raise ValueError("Unexpected joint type")
                    direction = np.fromstring(j.find("axis").get("xyz"), sep=" ")
                    axis = (
                        names.index(j.get("name")) + 7 * arm,
                        direction / np.linalg.norm(direction),
                    )
                chain.append((matrix, start, axis))
            self.paths.append(chain)

    def __call__(self, u):
        from scipy.spatial.transform import Rotation

        q = np.asarray(u, dtype=np.float64)
        if q.shape != (14,) or not np.isfinite(q).all():
            raise ValueError("Invalid robot pose")
        hands = []
        for chain in self.paths:
            p = self.bias
            for r, t, axis in chain:
                if axis is not None:
                    index, v = axis
                    p = Rotation.from_rotvec(q[index] * v).apply(p)
                p = r @ p + t
            hands.append(p)
        return np.stack(hands)

    def pose(self, arm, q):
        from scipy.spatial.transform import Rotation

        p = self.bias
        rotation = np.eye(3)
        for r, t, axis in self.paths[arm]:
            if axis is not None:
                index, v = axis
                r = r @ Rotation.from_rotvec(q[index % 7] * v).as_matrix()
            p = r @ p + t
            rotation = r @ rotation
        return p, rotation

    def translate(self, u, arm, offset):
        """Solve local IK keeping the gripper orientation fixed."""
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation

        out = np.array(u, copy=True)
        part = out.reshape(2, 7)[arm, :6]
        pos, rot = self.pose(arm, part)

        def residual(q):
            p, r = self.pose(arm, q)
            return np.r_[
                p - pos - offset, 0.12 * Rotation.from_matrix(r @ rot.T).as_rotvec()
            ]

        x = least_squares(residual, part.astype(float), max_nfev=22)
        if np.linalg.norm(x.fun) > 0.005 or np.abs(x.x - part).max() > 1.3:
            raise ValueError("No nearby solution for the requested translation")
        part[:] = x.x
        return out


@lru_cache(maxsize=1)
def hands():
    return Grippers()


def separation(a, b):
    fk = hands()
    return float(np.linalg.norm(fk(a) - fk(b), axis=1).max())
