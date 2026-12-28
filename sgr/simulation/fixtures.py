"""Training-only contact experiments with real recorded commands and RoboDojo physics.

The source demonstration defines a nominal contact pose. Only measurements after
executing the command assign labels. No simulation poses reach the deployed model.
"""

import math
from copy import deepcopy

import h5py
import numpy as np

from ..observations import read_joints


def grasp(path):
    with h5py.File(path) as data:
        action = read_joints(data, "action")
        grips = action.reshape(len(action), 2, -1)[:, :, -1]
        j, hand = np.argwhere(grips < 0.65)[0]
        arm = ("left", "right")[hand]
        pose = data[f"state/{arm}_ee_poses"][:]
    w, x, y, z = pose[:, 3:].T
    axis = np.stack(
        [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], -1
    )
    tip = pose[:, :3] + 0.15757 * axis
    k = j + int(np.argmin(tip[j : j + 20, 2]))
    yaw = math.atan2(
        1 - 2 * (x[k] * x[k] + z[k] * z[k]), 2 * (x[k] * y[k] - w[k] * z[k])
    )
    # Index the options by the demonstrated motion, never by a simulated outcome.
    lift = k + int(np.flatnonzero(tip[k:, 2] > tip[k, 2] + 0.015)[0])
    peak = lift + int(np.argmax(tip[lift : lift + 13, 2]))
    return action, int(hand), int(j), tip[k, :2].astype(float), yaw, k, lift, peak


def alternatives(action, hand, k, lift, peak):
    """Reproduce a short lift, then continue or return for one more grasp."""
    grip = 7 * hand + 6
    advance = action[np.minimum(np.arange(lift + 1, lift + 25), peak)]
    descend = np.linspace(action[lift], action[k], 7, dtype=action.dtype)
    descend[:, grip] = 1.0
    close = np.repeat(action[k : k + 1], 5, axis=0)
    close[:, grip] = action[lift, grip]
    raise_arm = action[np.linspace(k, peak, 12).round().astype(int)]
    raise_arm[:, grip] = action[lift, grip]
    retry = np.concatenate([descend, close, raise_arm])
    return np.stack([advance, retry])


def fixture(scene, task, point, yaw):
    """Move one training prop to the measured tip, preserving asset height/physics."""
    scene = deepcopy(scene)
    objects = [v for group in scene["Rigid"].values() for v in group]
    obj = min(objects, key=lambda v: np.linalg.norm(v["default_pos"][:2] - point))
    obj["default_pos"][:2] = point.tolist()
    if task == "deposit_coin":
        angle = yaw % math.pi - math.pi / 2
        stand = scene["Geometry"]["vertical_coin_stand"][0]
        stand["default_pos"][:2] = point.tolist()
        c, s = math.cos(angle / 2), math.sin(angle / 2)
        stand["default_ori"] = [c, 0.0, 0.0, s]
        obj["default_ori"] = (np.array([-s, -s, c, c]) / math.sqrt(2)).tolist()
        bank = scene["Geometry"]["piggy_bank"][0]
        if np.linalg.norm(bank["default_pos"][:2] - point) < 0.19:
            bank["default_pos"][0] = -math.copysign(0.35, point[0])
    elif task == "insert_tubes":
        angle = (yaw + math.pi / 2) % math.pi - math.pi / 2
        # test_tube/00002 spans y=[0, 0.1404] m. Its origin is the bottom.
        axis = np.array([-math.sin(angle), math.cos(angle)])
        obj["default_pos"][:2] = (point - 0.085 * axis).tolist()
        obj["default_ori"] = [math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)]
    elif task != "stack_blocks":
        raise ValueError("No contact fixture for this asset")
    # Keep all other rigid bodies clear of the contact intervention.
    occupied = [point]
    for other in objects:
        if other is obj:
            continue
        if task == "insert_tubes":
            # Keep the two horizontal tubes clear of the rack and the intervention.
            other["default_pos"][:2] = [
                -math.copysign(0.23 + 0.10 * (len(occupied) - 1), point[0]),
                -0.22,
            ]
            other["default_ori"] = [1, 0, 0, 0]
            occupied.append(np.asarray(other["default_pos"][:2]))
            continue
        pos = np.asarray(other["default_pos"][:2])
        if any(np.linalg.norm(a - pos) < 0.135 for a in occupied):
            pos = max(
                (np.array([x, -0.21]) for x in [-0.39, -0.18, 0.18, 0.39]),
                key=lambda p: min(np.linalg.norm(a - p) for a in occupied),
            )
            other["default_pos"][:2] = pos.tolist()
        occupied.append(pos)
    return scene
