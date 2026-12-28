"""Reset arms near a demonstration contact in a newly instantiated physical layout."""

import json
from copy import deepcopy

import numpy as np
import torch

from ..observations import joint_action, observation
from .fixtures import alternatives, fixture, grasp
from .main import location, write


def initialize_joints(env, positions):
    manager = env.robot_manager
    commands = [joint_action(q) for q in positions]
    manager.control_manager.reset()
    for robot, actor in zip(manager.robot_list, manager.robot_key, strict=True):
        name = manager.process_name(robot.arm_name)
        grip = manager.process_name(robot.gripper_name)
        q = actor.data.joint_pos.clone()
        q[:, robot.arm_joint_indices] = q.new_tensor(
            np.stack([c[name] for c in commands])
        )
        normalized = q.new_tensor([float(c[grip][0]) for c in commands])
        lo, hi = robot.gripper_scale
        g = lo + (hi - lo) * (
            normalized if robot.gripper_move["sign"] == 1 else 1 - normalized
        )
        _, scale, offset = robot.gripper_move["mimic"]
        q[:, robot.gripper_joint_indices] = torch.stack([g, g * scale + offset], 1)
        actor.write_joint_state_to_sim(q, torch.zeros_like(q))
        actor.set_joint_position_target(q)
        actor.set_joint_velocity_target(torch.zeros_like(q))
    manager.set_robot_init_state()


def heights(env, i):
    layout = env.reward_manager.func_parser.layout_manager
    names = sorted(obj["inst_name"] for obj in layout.get_layout_records(i, "Rigid"))
    return np.array(
        [float(layout.get_instance_pose(inst_name=n, env_idx=i)[0][2]) for n in names]
    )


class ResetBatch:
    def __init__(self, args, manager, jobs):
        self.args = args
        data = json.loads((args.base / "index.json").read_text())
        fold = ("train", "val", "test")[args.seed]
        src = [
            e
            for e in data["episodes"]
            if e["task"] == args.task and e["source"] == "demo" and e["split"] == fold
        ]
        if not src or args.task in data["holdout"]:
            raise ValueError("Need in-fold demonstration boundaries")
        scenes = {}
        self.rows = {}
        for n, variant, _ in jobs:
            if n in self.rows:
                continue
            ep = src[n]
            a, hand, closing, point, yaw, k, lift, peak = grasp(ep["path"])
            # Spread resets around approach, then match the perturbation across both branches.
            start = max(0, closing - 6 - 2 * (n % 4))
            end = min(lift + 3, peak)
            prefix = a[np.linspace(start, end, 24).round().astype(int)]
            options = (
                alternatives(a, hand, k, end, peak) if args.mode == "reset" else None
            )
            template = manager.get_seed_scene_info(
                manager.seed_list[n % len(manager.seed_list)]
            )
            scenes[n] = fixture(template, args.task, point, yaw)
            self.rows[n] = ep["id"], start, prefix, options, hand * 7 + 6
        manager.get_seed_scene_info = lambda i: deepcopy(scenes[jobs[i][0]])

    def run(self, env, jobs, bundle):
        args = self.args
        idx = list(range(len(jobs)))
        rows = [self.rows[n] for n, _, _ in jobs]
        prefix = np.stack([item[2] for item in rows])
        for i, (_, v, _) in enumerate(jobs):
            if v.startswith(("miss_", "open_")):
                # In one branch close in free space, in the other keep fingers open.
                prefix[i, : -2 if v.startswith("miss_") else None, rows[i][-1]] = 1.0
        initialize_joints(env, prefix[:, 0])

        def step(cmd):
            if list(env.get_running_env_idx_list()) != idx:
                raise RuntimeError("Terminated contact intervention")
            env.take_action_batch([joint_action(x) for x in cmd], idx)

        def observe():
            env.obs_manager.render_for_capture()
            obs = env.obs_manager.get_obs(env_idx_list=idx)
            return [observation(obs[i]) for i in idx]

        def height():
            return np.stack([heights(env, i) for i in idx])

        for _ in range(3):
            step(prefix[:, 0])
        baseline = height()
        agents = None
        if bundle is not None:
            from ..policy import Policy

            agents = [
                Policy(bundle, variant=v.split("_")[1], seed=1000 * args.seed + n)
                for n, v, _ in jobs
            ]
        events = [[] for _ in idx]
        for t in range(24):
            if agents and t % bundle.period == 0:
                for i, obs in enumerate(observe()):
                    # Observe only the actual camera stream. No simulator gate/phase input.
                    agents[i].observe(*obs)
            step(prefix[:, t])
        if agents:
            # No alternative commands exist in a policy probe. A missing
            # model update must abort instead of replaying the demonstration.
            actual = np.full(
                (len(rows), 48, prefix.shape[-1]), np.nan, dtype=prefix.dtype
            )
        else:
            actual = np.stack(
                [
                    item[3][int(jobs[i][1].endswith("retry"))]
                    for i, item in enumerate(rows)
                ]
            )
            actual = np.concatenate(
                [actual, np.repeat(actual[:, -1:], 24, axis=1)], axis=1
            )
        times, states, images, deltas = [], [], [], []
        for t in range(49):
            if t % 4 == 0 or agents and t % bundle.period == 0:
                obs = observe()
                times.append(t)
                states.append(np.stack([o[1] for o in obs]))
                images.append(np.stack([o[0] for o in obs]))
                deltas.append(height() - baseline)
                if t < 48 and agents and t % bundle.period == 0:
                    for i, o in enumerate(obs):
                        cmd, event = agents[i].propose(*o)
                        events[i].append(event)
                        actual[i, t : t + len(cmd)] = cmd[: 48 - t]
            if t < 48:
                if not np.isfinite(actual[:, t]).all():
                    raise RuntimeError("Missing or non-finite policy command")
                step(actual[:, t])
        if env.unstable_envs or not all(int(env.take_action_cnt[i]) == 75 for i in idx):
            raise RuntimeError("Unstable or incomplete reset")
        for i, job in enumerate(jobs):
            dz = np.stack(deltas)[:, i]
            if not np.isfinite(dz).all():
                raise ValueError("Invalid measurement")
            # Recovery must start with no lifted object and end with the SAME
            # object stably above the support by >= 3 cm, including a settling period.
            empty = bool(dz[0].max() < 0.01)
            elevated = bool(dz[0].max() >= 0.02)
            stable = bool(np.any(dz[-3:].min(0) >= 0.03))
            q = np.stack(states)[:, i]
            if not agents:
                target = location(args, job).with_suffix(".npz")
                target.parent.mkdir(exist_ok=True, parents=True)
                np.savez(
                    target,
                    times=times,
                    q=q,
                    rgb=np.stack(images)[:, i],
                    action=actual[i],
                    dz=dz,
                )
            write(
                args,
                job,
                {
                    "source_demo": rows[i][0],
                    "boundary": rows[i][1],
                    "instruction": obs[i][2],
                    "reset_q": prefix[i, 0].tolist(),
                    "contact_q": q[0].tolist(),
                    "dz": dz.tolist(),
                    "times": times,
                    "empty": empty,
                    "elevated": elevated,
                    "stable": stable,
                    "recovered": empty and stable,
                    "teacher": not agents
                    and empty
                    and stable
                    and job[1].endswith("retry"),
                    "checkpoint": bundle.info["weights_sha256"] if agents else None,
                    "events": events[i],
                },
            )
