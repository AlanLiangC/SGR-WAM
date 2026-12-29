"""Isolated RoboTwin 2.0 simulator. Uses the native ALOHA qpos controller and task judge."""

import importlib
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

CAMERAS = ("head_camera", "left_camera", "right_camera")


def init():
    root = Path(os.environ["ROBOTWIN_ROOT"]).resolve()
    os.chdir(root)
    sys.path[:0] = [str(root), str(root / "description/utils")]
    cv2.setNumThreads(1)


def read(path):
    return yaml.safe_load(Path(path).read_text())


def setup(task, seed, robot=None, *, env=None):
    cfg = read("task_config/demo_clean.yml")
    robot_path = read("task_config/_embodiment_config.yml")[cfg["embodiment"][0]][
        "file_path"
    ]
    camera = read("task_config/_camera_config.yml")[cfg["camera"]["head_camera_type"]]
    cfg.update(
        task_name=task,
        task_config="demo_clean",
        ckpt_setting="sgr",
        eval_mode=True,
        eval_video_log=False,
        render_freq=0,
        save_data=False,
        head_camera_h=camera["h"],
        head_camera_w=camera["w"],
        dual_arm_embodied=True,
    )
    for side in ("left", "right"):
        cfg[side + "_robot_file"] = robot_path
        cfg[side + "_embodiment_config"] = read(robot_path + "/config.yml")
    cfg["data_type"] = {k: k in ("rgb", "qpos") for k in cfg["data_type"]}
    random.seed(seed)
    if env is None:
        env = getattr(importlib.import_module("envs." + task), task)()
    if robot is not None:
        env.robot = robot
    env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **cfg)
    return env


def joints(env):
    r = env.robot
    return np.array(
        r.get_left_arm_jointState() + r.get_right_arm_jointState(), np.float32
    )


def observe(env):
    d = env.get_obs()
    rgb = np.stack(
        [
            cv2.resize(
                d["observation"][cam]["rgb"], (192, 144), interpolation=cv2.INTER_AREA
            )
            for cam in CAMERAS
        ]
    )
    return rgb, np.asarray(d["joint_action"]["vector"], dtype=np.float32)


def plan(env):
    commands = []
    env._take_picture = lambda: commands.append(joints(env))
    try:
        result = env.play_once()
    finally:
        del env._take_picture
    if not env.plan_success or not env.check_success():
        raise ValueError("No successful expert plan")
    from generate_episode_instructions import generate_episode_descriptions

    texts = generate_episode_descriptions(env.task_name, [result["info"]], 100)
    return np.stack(commands[1:]), texts[0]["seen"][0]
