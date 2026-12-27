"""Training-only contact experiments with real recorded commands and RoboDojo physics.

The source demonstration defines a nominal contact pose. Only measurements after
executing the command assign labels. No simulation poses reach the deployed model.
"""

import math
from copy import deepcopy

import h5py
import numpy as np

from .data import index, records
from .observations import joint_action, observation, read_joints
from .rollout import locations, outcome, snapshot, write_record


def grasp(path, *, pushing=False, recovery=False):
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
    if pushing:
        # Locate the first lateral sweep close to table height within the replay.
        low = np.flatnonzero(tip[:71, 2] < 0.780)
        k = min(int(low[0]) if len(low) else 60, 60)
        direction = tip[k + 10, :2] - tip[k, :2]
        return (
            action,
            int(hand),
            k,
            tip[k, :2].astype(float),
            math.atan2(*direction[::-1]),
        )
    k = j + int(np.argmin(tip[j : j + 20, 2]))
    yaw = math.atan2(
        1 - 2 * (x[k] * x[k] + z[k] * z[k]), 2 * (x[k] * y[k] - w[k] * z[k])
    )
    if recovery:
        # Index the options by the demonstrated motion, never by a simulated outcome.
        lift = k + int(np.flatnonzero(tip[k:, 2] > tip[k, 2] + 0.015)[0])
        peak = lift + int(np.argmax(tip[lift : lift + 13, 2]))
        return action, int(hand), int(j), tip[k, :2].astype(float), yaw, k, lift, peak
    return action, int(hand), int(j), tip[k, :2].astype(float), yaw


def alternatives(action, hand, closing, k, lift, peak, *, miss):
    """Reproduce a short lift, then continue or return for one more grasp."""
    grip = 7 * hand + 6
    prefix = action[np.linspace(0, lift, 48).round().astype(int)]
    if miss:
        # Disable closure during the approach. Measure the outcome even if
        # an object is moved unintentionally.
        prefix[max(0, int(47 * (closing - 3) / lift)) :, grip] = 1.0
    advance = action[np.minimum(np.arange(lift + 1, lift + 25), peak)]
    descend = np.linspace(action[lift], action[k], 7, dtype=action.dtype)
    descend[:, grip] = 1.0
    close = np.repeat(action[k : k + 1], 5, axis=0)
    close[:, grip] = action[lift, grip]
    raise_arm = action[np.linspace(k, peak, 12).round().astype(int)]
    raise_arm[:, grip] = action[lift, grip]
    retry = np.concatenate([descend, close, raise_arm])
    return prefix, np.stack([advance, retry])


def fixture(scene, task, point, yaw):
    """Move one training prop to the measured tip, preserving asset height/physics."""
    scene = deepcopy(scene)
    objects = [v for group in scene["Rigid"].values() for v in group]
    obj = min(objects, key=lambda v: np.linalg.norm(v["default_pos"][:2] - point))
    obj["default_pos"][:2] = point.tolist()
    if task == "push_T":
        target = scene["Geometry"]["t_cushion"][0]
        axis = np.array([math.cos(yaw), math.sin(yaw)])
        target["default_pos"][:2] = np.clip(
            point + 0.13 * axis, [-0.49, -0.30], [0.49, 0.08]
        ).tolist()
        obj["default_ori"] = target["default_ori"] = [
            math.cos(yaw / 2),
            0.0,
            0.0,
            math.sin(yaw / 2),
        ]
    elif task == "deposit_coin":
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


class Replay:
    def __init__(self, args, manager, jobs):
        self.args = args
        meta = index(args.replay)
        if meta["horizon"] != 24 or args.task in meta["holdout"]:
            raise ValueError(
                "Replay requires 24-step demonstrations of a non-held-out task"
            )
        fold = ("train", "val", "test")[args.seed]
        source = [
            e
            for e in meta["episodes"]
            if e["task"] == args.task and e["source"] == "demo" and e["split"] == fold
        ]
        self.rows = {}
        self.layouts = {}
        self.options = {}
        self.selector = None
        if args.selector:
            from .policy import Bundle

            self.selector = Bundle(args.selector, "cuda:0")
            if (
                self.selector.info["mode"] != "joint"
                or self.selector.info["objective"] != "progress"
            ):
                raise ValueError("Use a joint progress checkpoint for the probe")
        for i, (number, variant, _) in enumerate(jobs):
            ep = source[number]
            pushing = args.task == "push_T"
            action, hand, closing, point, yaw, *motion = grasp(
                ep["path"], pushing=pushing, recovery=args.recovery
            )
            if args.recovery:
                prefix, options = alternatives(
                    action, hand, closing, *motion, miss=variant.startswith("miss_")
                )
                self.options[(number, variant)] = options
                action = np.concatenate(
                    [prefix, options[int(variant.endswith("_retry"))]]
                )
            if pushing:
                point += 0.067 * np.array([math.cos(yaw), math.sin(yaw)])
                if variant == "offset":
                    point += 0.085 * np.array([-math.sin(yaw), math.cos(yaw)])
                if variant == "hold":
                    action[closing - 4 :] = action[closing - 5]
            elif variant == "offset":
                if args.task == "insert_tubes":
                    axis = np.array([math.cos(yaw), math.sin(yaw)])
                    point += math.copysign(0.045, axis[0] * point[0]) * axis
                else:
                    point[0] += 0.041 if point[0] < 0 else -0.041
            if variant == "open":
                action[closing - 3 :, hand * 7 + 6] = 1.0
            # A different template set and different demonstration fold for every seed.
            template = manager.get_seed_scene_info(number % len(manager.seed_list))
            self.layouts[i] = fixture(template, args.task, point, yaw)
            self.rows[(number, variant)] = (ep["id"], action[:72].copy())
        manager.get_seed_scene_info = lambda i: deepcopy(self.layouts[i])

    def run(self, env, jobs):
        args = self.args
        current = [self.rows[(n, v)] for n, v, _ in jobs]
        windows = [[] for _ in jobs]
        events = [[] for _ in jobs]
        sentences = {}
        pending = [{} for _ in jobs]
        decisions = [{} for _ in jobs]
        # Every four steps start a window. Keep only fully executed 24-step commands.
        for t in range(72):
            active = env.get_running_env_idx_list()
            if not active:
                break
            if t % 4 == 0:
                pose = {i: snapshot(env, i, "progress", args.task) for i in active}
                if t <= 48:
                    env.obs_manager.render_for_capture()
                    obs = env.obs_manager.get_obs(env_idx_list=active)
                    for i in active:
                        rgb, q, sentences[i] = observation(obs[i])
                        if (
                            t == 48
                            and self.selector
                            and jobs[i][1].endswith(("_guided", "_first"))
                        ):
                            from .policy import Policy

                            n, v, _ = jobs[i]
                            agent = Policy(
                                self.selector,
                                "rank" if v.endswith("_guided") else "first",
                                candidates=args.candidates,
                                replan=24,
                                steps=args.steps,
                                seed=args.noise + 1000 * args.seed + n,
                                noise_scale=args.noise_scale,
                            )
                            agent.tick = t
                            command, event = agent.propose(rgb, q, sentences[i])
                            current[i][1][48:] = command
                            decisions[i] = dict(
                                **event, checkpoint=self.selector.info["weights_sha256"]
                            )
                        elif t == 48 and self.selector:
                            import torch

                            n, v, _ = jobs[i]
                            options = self.options[n, v]
                            model = self.selector
                            with torch.inference_mode():
                                state = torch.tensor(q[None], device=model.device)
                                ctx = model.net.encode(
                                    torch.tensor(rgb[None], device=model.device),
                                    state,
                                    model.vector(sentences[i])[None],
                                )
                                probs = (
                                    model.net.logits(
                                        ctx,
                                        state,
                                        torch.tensor(
                                            options[None], device=model.device
                                        ),
                                    )
                                    .sigmoid()[0]
                                    .tolist()
                                )
                            selected = (
                                int(np.argmax(probs)) if v.endswith("_rank") else 0
                            )
                            current[i][1][48:] = options[selected]
                            decisions[i] = dict(
                                scores=probs,
                                selected=selected,
                                checkpoint=model.info["weights_sha256"],
                            )
                        row = records(1, 24)
                        row["start"], row["q"], row["rgb"], row["action"] = (
                            t,
                            q,
                            rgb,
                            current[i][1][t : t + 24],
                        )
                        pending[i][t] = (pose[i], row)
            env.take_action_batch(
                [joint_action(current[i][1][t]) for i in active], active
            )
            if t >= 23 and (t + 1) % 4 == 0:
                for i in active:
                    before, row = pending[i].pop(t + 1 - 24)
                    after = snapshot(env, i, "progress", args.task)
                    y = outcome(
                        before, after, "progress", complete=True, task=args.task
                    )
                    row["y"] = y
                    # A proposal can change at step 48. Overlapping prefix windows
                    # must log the actual commands, even when the arm was reranked.
                    row["action"] = current[i][1][t + 1 - 24 : t + 1]
                    if (
                        args.recovery
                        and not args.selector
                        and t == 71
                        and jobs[i][1] == "miss_retry"
                        and y == 1
                        and np.max(before[4:] - np.asarray(events[i][0]["before"][4:]))
                        < 0.01
                    ):
                        row["teach"] = True
                    windows[i].append(row)
                    events[i].append(
                        dict(
                            start=t + 1 - 24,
                            before=before.tolist(),
                            after=after.tolist(),
                            observed=y,
                        )
                    )
        if env.unstable_envs:
            raise ValueError(f"Unstable replay batch {env.unstable_envs}")
        for i, job in enumerate(jobs):
            steps = int(env.take_action_cnt[i])
            if not windows[i] or (steps != 72 and not env.end_flag[i]):
                raise ValueError(f"Incomplete replay {job}")
            stem, archive = locations(args, job)
            meta = dict(
                id=stem.stem,
                task=args.task,
                instruction=sentences[i],
                seed=args.seed,
                layout=job[0],
                mode="replay",
                objective="progress",
                horizon=24,
                policy=job[1],
                source_demo=current[i][0],
                recovery=args.recovery,
                decision_at=48 if args.recovery else None,
                selection=decisions[i],
                steps=steps,
                ended_early=steps < 72,
                executed=[24] * len(windows[i]),
                truncated=True,
            )
            write_record(stem, archive, meta, windows[i], events[i])
            print(
                "Recorded replay", job, meta["positive"], meta["negative"], flush=True
            )
