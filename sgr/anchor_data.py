"""Rendering-only contact supervision. Never invoked by an evaluation."""

import json
import math
import time
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from .actor import BOTTOM, LEFT, RIGHT, TOP
from .motor import ROOT, Motor, action_dict, load_motor, skip_vision
from .rollout import random_scene


@lru_cache(maxsize=1)
def slot_offset():
    with (ROOT / "Assets/Object/RoboDojo/Geometry/piggy_bank/00000/metadata.json").open() as file:
        frames = json.load(file)["passive"]["functional"]["slot_opening"]["frame"]
    return np.asarray(frames)[:, :3].mean(axis=0)


def targets(scene):
    stand = scene["Geometry"]["vertical_coin_stand"][0]
    bank = scene["Geometry"]["piggy_bank"][0]
    rotation = Rotation.from_quat(np.roll(bank["default_ori"], -1))
    angle = 2 * math.atan2(stand["default_ori"][-1], stand["default_ori"][0])
    yaw = 2 * math.atan2(bank["default_ori"][-1], bank["default_ori"][0])
    slot = bank["default_pos"] + rotation.apply(slot_offset())
    return np.array(
        [[*stand["default_pos"][:2], angle], [*slot[:2], yaw - math.copysign(math.pi / 2, yaw)]],
        np.float32,
    )


def capture(env, opts, template):
    ids = list(range(env.num_envs))
    # Use the existing primitive's active view, with the two wrists out of the way.
    decoder = skip_vision(load_motor())
    motors = [Motor(decoder) for _ in ids]
    env.obs_manager.render_for_capture()
    obs = env.obs_manager.get_obs(env_idx_list=ids)
    active = [i for i in ids if i not in env.unstable_envs]
    for _ in range(18):
        commands = [action_dict(motors[i].act(obs[i])) for i in active]
        env.take_action_batch(commands, active)
        if opts.mode == "fresh":
            env.obs_manager.render_for_capture()
            obs = env.obs_manager.get_obs(env_idx_list=ids)
    if opts.mode == "fresh":
        examples = np.array(env.env_seeds)
        scenes = [random_scene(template, (10_000 + int(num)) * 4) for num in examples]
        save(env, opts, obs, scenes, examples, start=time.monotonic())
        return
    lm = env.scene_manager.layout_manager
    objects = {}
    for i in ids:
        for key in ("vertical_coin_stand", "piggy_bank", "coin0"):
            objects[i, key] = lm.get_scene_object(i, lm.get_instance_name(i, key))
    start = time.monotonic()
    for j in range(opts.start, opts.start + opts.count, len(ids)):
        scenes = [random_scene(template, (10_000 + j + i) * 4) for i in ids]
        for i, scene in enumerate(scenes):
            for obj in (
                scene["Geometry"]["vertical_coin_stand"][0],
                scene["Geometry"]["piggy_bank"][0],
                scene["Rigid"]["coin"][0],
            ):
                inst = objects[i, obj["label"]]
                inst.default_pos = obj["default_pos"]
                inst.default_ori = obj["default_ori"]
                inst.apply_saved_pose()
        for _ in range(16):
            env.sim_step(render=False)
        # Reduce temporal rendering history after a pose reset.
        for _ in range(opts.views):
            env.obs_manager.render_for_capture()
            data = env.obs_manager.get_obs(env_idx_list=ids)
        save(env, opts, data, scenes, j + np.arange(len(ids)), start)


def save(env, opts, data, scenes, examples, start):
    rgb = np.stack(
        [
            data[i]["vision"]["cam_head"]["color"][TOP:BOTTOM, LEFT:RIGHT, :3]
            for i in range(len(examples))
        ]
    )
    if not rgb.any((1, 2, 3)).all():
        raise ValueError("Blank camera frame after reset")
    target = np.stack([targets(scene) for scene in scenes])
    pos, _ = env.reward_manager.func_parser.get_label_pose("coin0")
    gap = np.linalg.norm(target[:, 0, :2] - np.array(pos)[:, :2], axis=-1)
    if env.unstable_envs:
        print("Unstable contact examples", examples[list(env.unstable_envs)], flush=True)
        gap[list(env.unstable_envs)] = np.inf
    np.savez(
        opts.output / f"anchors_{examples[0]:06}.npz", rgb=rgb, target=target, gap=gap, ids=examples
    )
    print("RENDER", examples[0], f"{gap.max() * 1000:.2f}mm", time.monotonic() - start, flush=True)
