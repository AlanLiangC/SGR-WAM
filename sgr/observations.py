"""Identical RGB and proprioception boundaries for HDF5, native rollouts and deployment."""

from functools import lru_cache

import cv2
import numpy as np
from XPolicyLab.utils.process_data import (
    decode_image_bit,
    get_action_dim,
    get_robot_action_dim_info,
    pack_robot_state,
    unpack_robot_state,
)

ROBOT = "arx_x5"
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
HEIGHT, WIDTH = 144, 192
ACTION_DIM = get_action_dim(ROBOT, "joint")


@lru_cache(maxsize=1)
def robot():
    return get_robot_action_dim_info(ROBOT)


def resize(image):
    if image.ndim != 3 or image.shape[-1] < 3 or image.dtype != np.uint8:
        raise ValueError("Expected uint8 colour image")
    return cv2.resize(image[..., :3], (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)


def text(value):
    if isinstance(value, bytes):
        value = value.decode()
    if not isinstance(value, str) or not value.strip():
        raise ValueError("A natural language instruction is required")
    return " ".join(value.split())


def observation(obs):
    rgb = np.stack([resize(obs["vision"][k]["color"]) for k in CAMERAS])
    q = pack_robot_state(obs, "joint", robot()).astype(np.float32)
    if q.shape != (ACTION_DIM,) or not np.isfinite(q).all():
        raise ValueError("Invalid robot state")
    return rgb, q, text(obs.get("instruction") or obs.get("instructions"))


def joint_action(action):
    return unpack_robot_state(np.asarray(action, dtype=np.float32), "joint", robot())


def read_joints(handle, name):
    data = {k: v[:] for k, v in handle[name].items() if k.endswith("_joint_states")}
    return pack_robot_state(
        {name: data}, "joint", robot(), source_type="dataset", state_type=name
    ).astype(np.float32)


def demo_images(handle, starts):
    result = np.empty((len(starts), len(CAMERAS), HEIGHT, WIDTH, 3), dtype=np.uint8)
    for i, camera in enumerate(CAMERAS):
        source = handle[f"vision/{camera}/colors"]
        # One contiguous HDF5 read per block for native-rate windows. A fixed
        # bound avoids materialising all three cameras of long demonstrations.
        dense = len(starts) > 1 and np.all(np.diff(starts) == 1)
        if dense:
            for j in range(0, len(starts), 128):
                t = int(starts[j])
                frames = source[t : t + min(128, len(starts) - j)]
                for k, frame in enumerate(frames):
                    result[j + k, i] = resize(decode_image_bit(frame))
        else:
            for j, t in enumerate(starts):
                result[j, i] = resize(decode_image_bit(source[int(t)]))
    return result
