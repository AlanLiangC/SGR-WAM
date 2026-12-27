"""Local paired Isaac Sim evaluation with native RoboDojo physics and success."""

import hashlib
import json
import time

import numpy as np

from .demos import tip
from .faults import Actuator
from .motor import ARMS, action_dict, joints, wrist
from .policy import Policy, Weights
from .recording import frame, video_writers
from .train import LIFT, PROBE


def episodes(env, opts):
    batch = env.num_envs
    jobs = opts.jobs[env.seed_manager.idx - batch : env.seed_manager.idx]
    assert [j[0] for j in jobs] == env.env_seeds
    seed = int(env.seed_manager.eval_seed)
    checkpoint = opts.checkpoint
    signature = hashlib.sha256((checkpoint / "world.safetensors").read_bytes()).hexdigest()
    actor = checkpoint / "actor.safetensors"
    actor_signature = hashlib.sha256(actor.read_bytes()).hexdigest()
    weights = Weights.load(checkpoint)
    agents = [Policy(weights, policy) for _, policy, _ in jobs]
    faults = [Actuator(f) for _, _, f in jobs]
    stems = [opts.output / f"s{seed}_{j:02}_{mode}_{fault}" for j, mode, fault in jobs]
    traces, frames = [[] for _ in jobs], [{} for _ in jobs]
    if any(p.with_suffix(".json").exists() for p in stems):
        raise FileExistsError("Refusing to overwrite a completed evaluation")
    print("EVALUATE", jobs, signature, flush=True)
    start = time.monotonic()
    with video_writers(stems, opts.video) as videos:
        while not env.is_episode_end():
            active = env.get_running_env_idx_list()
            env.obs_manager.render_for_capture()
            obs = env.obs_manager.get_obs(env_idx_list=active)
            pos, ori = env.reward_manager.func_parser.get_label_pose("coin0")
            if not traces[0]:
                bank, bank_q = env.reward_manager.func_parser.get_label_pose("piggy_bank")
            actions = []
            for i in active:
                agent, ob = agents[i], obs[i]
                motor = agent.motor
                k = agent.step
                if opts.video:
                    videos[i].append(frame(ob))
                t = motor.phase
                if t == motor.boundary and agent.hold is None:
                    frames[i][f"wrist{len(agent.decisions)}"] = wrist(ob, motor.hand)
                    frames[i][f"q{len(agent.decisions)}"] = joints(ob)
                before = time.perf_counter()
                command = agent.act(ob)
                latency = time.perf_counter() - before
                applied = faults[i].apply(command.copy(), k, motor.boundary, motor.hand)
                actions.append(action_dict(applied))
                xyz = tip(np.stack([ob["state"][a + "_ee_pose"] for a in ARMS]))
                traces[i].append((t, pos[i], ori[i], command, applied, xyz, latency))
            env.take_action_batch(actions, active)
    native = env.reward_manager.get_score(reward_lst=[float(s) for s in env.success])
    for i, (stem, job, agent) in enumerate(zip(stems, jobs, agents, strict=True)):
        layout, mode, fault = job
        steps = int(env.take_action_cnt[i])
        assert len(traces[i]) == steps and i not in env.unstable_envs
        phase, coin, orient, cmd, applied, xyz, latency = map(np.asarray, zip(*traces[i], strict=True))
        dz = coin[:, 2] - coin[0, 2]
        info = dict(
            seed=seed,
            layout=layout,
            policy=mode,
            fault=fault,
            steps=steps,
            success=bool(env.success[i]),
            score=float(native[i]),
            checkpoint=signature,
            actor=actor_signature,
            decisions=agent.decisions,
            lift=bool(dz.max() >= LIFT),
            initial=coin[0].tolist(),
            bank=np.array(bank[i]).tolist(),
            latency_ms=np.percentile(latency * 1000, [50, 95, 100]).tolist(),
        )
        for j, event in enumerate(agent.decisions):
            k = event["step"]
            event["rise_mm"] = float(dz[k] * 1000)
            event["held"] = bool(dz[k] >= PROBE)
            event["lift_60"] = bool(dz[k + 60] >= LIFT)
            side = ARMS.index(event["hand"])
            xy = xyz[k : k + 61, side, :2]
            event["travel_mm"] = float(np.linalg.norm(xy - xy[0], axis=-1).max() * 1000)
        np.savez(
            stem.with_suffix(".npz"),
            phase=phase,
            coin=coin,
            ori=orient,
            planned=cmd,
            applied=applied,
            xyz=xyz,
            bank=bank[i],
            bank_q=bank_q[i],
            latency=latency,
            **frames[i],
        )
        stem.with_suffix(".json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
        print(
            "RESULT",
            stem.name,
            info["success"],
            info["score"],
            agent.decisions,
            time.monotonic() - start,
            flush=True,
        )
