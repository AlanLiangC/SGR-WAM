"""Separate RoboDojo experiment for the placement check. Launch through scripts/place.sh."""

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np

from .sim import LocalClient, ROOT


def jobs_for(mode, seed, start, count):
    jobs = []
    for index in range(start, start + count):
        if mode == "collect":
            conditions = [(a, "slip" if index % 2 else "none") for a in range(3)]
        else:
            conditions = [
                (a, f) for a in ("world", "place") for f in ("none", "shallow")
            ]
        random.Random(83823 + index + seed * 1000).shuffle(conditions)
        jobs.extend((index, a, f) for a, f in conditions)
    return jobs


def stem(directory, mode, seed, index, action, fault):
    name = (
        f"g{index:05}_{action}"
        if mode == "collect"
        else f"s{seed}_{index:02}_{action}_{fault}"
    )
    return directory / name


def needs_image(agent):
    m = agent.motor
    tick = m.phase - 16 * int(m.relay)
    return agent.hold is None and (
        m.phase in (0, 17, 18, 63, 64, m.boundary)
        or abs(tick - 213) <= 2
        or agent.due()
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def episodes(env, opts, jobs):
    from .demos import tip
    from .faults import Actuator
    from .motor import ARMS, action_dict, joints, wrist
    from .placement import Placement, load_head
    from .policy import Weights
    from .recording import frame, video_writers

    collect = opts.mode == "collect"
    w = Weights.load(opts.checkpoint)
    head = None if collect else load_head(opts.head)
    seed = int(env.seed_manager.eval_seed)
    paths = [stem(opts.output, opts.mode, seed, *j) for j in jobs]
    if any(p.with_suffix(".json").exists() for p in paths):
        raise FileExistsError("A placement trial already exists, use a clean batch")
    agents = [
        Placement(w, head, a if collect else 0 if a == "world" else None)
        for _, a, _ in jobs
    ]
    faults = [Actuator(f) for _, _, f in jobs]
    traces, frames = [[] for _ in jobs], [{} for _ in jobs]
    print("PLACEMENT", opts.mode, seed, jobs, flush=True)
    start = time.monotonic()
    with video_writers(paths, not collect) as videos:
        while not env.is_episode_end():
            active = env.get_running_env_idx_list()
            if not active:
                break
            if not collect or any(needs_image(agents[i]) for i in active):
                env.obs_manager.render_for_capture()
                obs = env.obs_manager.get_obs(env_idx_list=active)
            coin, ori = env.reward_manager.func_parser.get_label_pose("coin0")
            if not traces[0]:
                bank, bank_q = env.reward_manager.func_parser.get_label_pose(
                    "piggy_bank"
                )
            commands = []
            for i in active:
                agent, ob = agents[i], obs[i]
                m, k = agent.motor, agent.step
                if not collect:
                    videos[i].append(frame(ob))
                    if m.phase == m.boundary and agent.hold is None:
                        frames[i][f"wrist{len(agent.decisions)}"] = wrist(ob, m.hand)
                        frames[i][f"q{len(agent.decisions)}"] = joints(ob)
                phase = m.phase
                begin = time.perf_counter()
                cmd = agent.act(ob)
                elapsed = time.perf_counter() - begin
                applied = faults[i].apply(cmd.copy(), k, m.boundary, m.hand)
                commands.append(action_dict(applied))
                xyz = (
                    None
                    if collect
                    else tip(np.stack([ob["state"][a + "_ee_pose"] for a in ARMS]))
                )
                traces[i].append((phase, coin[i], ori[i], cmd, applied, elapsed, xyz))
            env.take_action_batch(commands, active)
    scores = env.reward_manager.get_score(reward_lst=[float(s) for s in env.success])
    for i, (job, path, agent) in enumerate(zip(jobs, paths, agents, strict=True)):
        idx, policy, fault = job
        steps = int(env.take_action_cnt[i])
        if len(traces[i]) != steps or i in env.unstable_envs:
            raise RuntimeError(f"Incomplete trajectory {path}")
        phase, pos, rot, planned, applied, latency, xyz = map(
            np.asarray, zip(*traces[i], strict=True)
        )
        dz = pos[:, 2] - pos[0, 2]
        if agent.placement is not None:
            frames[i]["placement"] = agent.frame
        info = dict(
            seed=seed,
            layout=idx,
            policy=policy,
            fault=fault,
            steps=steps,
            score=float(scores[i]),
            success=bool(env.success[i]),
            checkpoint=digest(opts.checkpoint / "world.safetensors"),
            actor=digest(opts.checkpoint / "actor.safetensors"),
            head=None if collect else digest(opts.head / "place.safetensors"),
            placement=agent.placement,
            decisions=agent.decisions,
            lift=bool(dz.max() >= 0.08),
            initial=pos[0].tolist(),
            bank=bank[i].tolist(),
        )
        for event in agent.decisions:
            t = event["step"]
            event.update(
                held=bool(dz[t] >= 0.012),
                rise_mm=float(dz[t] * 1000),
                lift_60=bool(dz[t + 60] >= 0.08),
            )
            if not collect:
                hand = ARMS.index(event["hand"])
                xy = xyz[t : t + 61, hand, :2]
                event["travel_mm"] = float(np.linalg.norm(xy - xy[0], axis=-1).max())
        if not collect:
            frames[i]["xyz"] = xyz
        np.savez(
            path.with_suffix(".npz"),
            phase=phase,
            coin=pos,
            ori=rot,
            planned=planned,
            applied=applied,
            latency=latency,
            bank=bank[i],
            bank_q=bank_q[i],
            **frames[i],
        )
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
        tmp.replace(path.with_suffix(".json"))
        print(
            "SAVED",
            path.stem,
            info["success"],
            agent.placement,
            time.monotonic() - start,
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["collect", "eval"])
    p.add_argument("output", type=Path)
    p.add_argument("--start", type=int, required=True)
    p.add_argument(
        "--count", type=int, required=True, help="Number of groups or native layouts"
    )
    p.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/coin")
    p.add_argument("--head", type=Path, default=ROOT / "checkpoints/place")
    opts = p.parse_args(json.loads(os.environ["SGR_PLACE_ARGS"]))
    if opts.start < 0 or opts.count < 1:
        p.error("Invalid layout range")
    for key in ["output", "checkpoint", "head"]:
        setattr(opts, key, ROOT / getattr(opts, key))
    opts.output.mkdir(parents=True, exist_ok=True)
    from src.eval_client import main as client

    # isort: split
    from src.eval_client import eval_env
    from .rollout import random_scene

    create = client.create_eval_env
    batch = client.args_cli.num_envs
    jobs = jobs_for(opts.mode, client.args_cli.seed, opts.start, opts.count)
    ids = [idx for idx, _, _ in jobs]
    if len(ids) % batch:
        p.error("BATCH must evenly divide the number of trials")
    os.environ["EVAL_NUM"] = str(len(ids))

    def setup(*args, **kwargs):
        env = create(*args, **kwargs)
        manager = env.seed_manager
        if opts.mode == "collect":
            template = manager.get_seed_scene_info(0)
            manager.get_seed_scene_info = lambda index: random_scene(
                template, 4 * (30000 + index)
            )
        elif not set(ids) <= set(manager.seed_list):
            raise ValueError("Missing native layouts")
        manager.seed_list, manager.st_idx, manager.ed_idx = ids, 0, len(ids)

        def run():
            env.run_reward()
            env.get_score()
            if env.unstable_envs:
                raise RuntimeError(
                    f"Unstable reset for {env.env_seeds}: {env.unstable_envs}"
                )
            todo = jobs[manager.idx - batch : manager.idx]
            if env.env_seeds != [j[0] for j in todo]:
                raise ValueError("Unexpected active layouts")
            episodes(env, opts, todo)

        def fail(error):
            raise error

        env.run_eval = run
        env.record_batch_failure = fail
        return env

    eval_env.WsModelClient = LocalClient
    client.create_eval_env = setup
    client._eval_batch_from_deploy = lambda _: True
    client.main()


if __name__ == "__main__":
    main()
