"""Observe an unmodified FastWAM with a local XPolicyLab websocket server.

The stock FastWAM observation adapter overwrites its single current observation.
Only send the actual chunk-boundary observations, with all three RGB views.
"""

import json
import time
from collections import deque

import numpy as np

from .demos import tip
from .motor import ARMS, wrist
from .policy import Weights
from .recording import frame, video_writers
from .transfer import FirstLift, flatten


def episodes(env, opts):
    from XPolicyLab.utils.action_chunks import validate_action_batch

    seed = int(env.seed_manager.eval_seed)
    batch = env.num_envs
    jobs = opts.jobs[env.seed_manager.idx - batch : env.seed_manager.idx]
    assert all(
        mode in ("open", "guard", "refresh", "handback") and fault == "none"
        for _, mode, fault in jobs
    )
    assert [j[0] for j in jobs] == env.env_seeds
    stems = [opts.output / f"s{seed}_{idx:02}_fastwam_{mode}" for idx, mode, _ in jobs]
    weights = Weights.load(opts.checkpoint) if opts.checkpoint else None
    if any(mode != "open" for _, mode, _ in jobs) and weights is None:
        raise ValueError("Pass an SGR checkpoint to check an active FastWAM trajectory")
    monitors = [
        FirstLift(weights, mode in ("guard", "handback")) for _, mode, _ in jobs
    ]
    if any(p.with_suffix(".json").exists() for p in stems):
        raise FileExistsError("Refusing to overwrite a completed evaluation")
    start = time.monotonic()
    traces, queues = [[] for _ in jobs], [deque() for _ in jobs]
    frames = [{} for _ in jobs]
    env.model_client.call(func_name="reset")
    with video_writers(stems, opts.video) as videos:
        while not env.is_episode_end():
            active = env.get_running_env_idx_list()
            env.obs_manager.render_for_capture()
            obs = env.obs_manager.get_obs(env_idx_list=active)
            pos, _ = env.reward_manager.func_parser.get_label_pose("coin0")
            for i in active:
                monitors[i].observe(obs[i])
                event = monitors[i].event
                if monitors[i].switched:
                    # Never reuse an action from before the corrective grasp.
                    queues[i].clear()
                    followup = monitors[i].sgr.decisions
                    if (
                        jobs[i][1] == "handback"
                        and followup
                        and followup[0]["decision"] == "carry"
                    ):
                        assert monitors[i].step == followup[0]["step"] + 1
                        monitors[i].switched = False
                # Timing-only control. Keep the same FastWAM and prompt and
                # request a new chunk at this observation, exactly once.
                if (
                    jobs[i][1] == "refresh"
                    and event
                    and event["step"] == monitors[i].step
                    and event["carry"] < 0.5
                ):
                    event["decision"] = "refresh"
                    event["discarded"] = len(queues[i])
                    queues[i].clear()
            need = [i for i in active if not queues[i] and not monitors[i].switched]
            if need:
                for i in need:
                    obs[i]["env_idx"] = i
                env.model_client.call(
                    func_name="update_obs_batch", obs=[obs[i] for i in need]
                )
                chunks = env.model_client.call(func_name="get_action_batch", obs=need)
                size = validate_action_batch(chunks, len(need), env)
                for i, chunk in zip(need, chunks, strict=True):
                    queues[i].extend(chunk)
                print(
                    "CHUNK",
                    need,
                    len(traces[need[0]]),
                    size,
                    time.monotonic() - start,
                    flush=True,
                )
            actions = []
            for i in active:
                ob = obs[i]
                if opts.video:
                    videos[i].append(frame(ob))
                if monitors[i].switched:
                    policy = monitors[i].sgr
                    if (
                        policy.hold is None
                        and policy.motor.phase == policy.motor.boundary
                    ):
                        frames[i]["recheck"] = wrist(ob, policy.motor.hand)
                cmd = monitors[i].act(
                    ob, None if monitors[i].switched else queues[i].popleft()
                )
                xyz = tip(np.stack([ob["state"][a + "_ee_pose"] for a in ARMS]))
                action = flatten(cmd)
                for side, g in enumerate(action.reshape(2, -1)[:, -1]):
                    if g < 0.4 and xyz[side, 2] < 0.91:
                        frames[i][f"w_{len(traces[i])}_{side}"] = wrist(ob, side)
                traces[i].append((pos[i], action, xyz, flatten(ob["state"]), i in need))
                actions.append(cmd)
            env.take_action_batch(actions, active)
    native = env.reward_manager.get_score(reward_lst=[float(s) for s in env.success])
    for i, (stem, job) in enumerate(zip(stems, jobs, strict=True)):
        steps = int(env.take_action_cnt[i])
        assert len(traces[i]) == steps and i not in env.unstable_envs
        pos, cmd, xyz, q, query = map(np.asarray, zip(*traces[i], strict=True))
        dz = pos[:, 2] - pos[0, 2]
        monitor = monitors[i]
        if monitor.event:
            frames[i]["first0"] = monitor.frame
            k = monitor.event["step"]
            monitor.event["rise_mm"] = float(dz[k] * 1000)
        info = dict(
            policy="fastwam",
            mode=job[1],
            seed=seed,
            layout=job[0],
            steps=steps,
            check=monitor.event,
            followup=monitor.sgr.decisions
            if monitor.event and monitor.event["decision"] == "rescan"
            else [],
            score=float(native[i]),
            success=bool(env.success[i]),
            max_rise_mm=float(dz.max() * 1000),
            queries=np.flatnonzero(query).tolist(),
        )
        np.savez(
            stem.with_suffix(".npz"),
            coin=pos,
            planned=cmd,
            xyz=xyz,
            q=q,
            query=query,
            **frames[i],
        )
        stem.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
        print("RESULT", stem.name, info, time.monotonic() - start, flush=True)
