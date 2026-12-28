"""Unmodified RoboDojo layouts and official success. Delay is an actuator-only ablation."""

import numpy as np

from ..observations import joint_action, observation
from ..policy import Policy
from .main import write


def episodes(env, args, bundle, jobs):
    agents = [Policy(bundle, v, seed=1000 * args.seed + n) for n, v, _ in jobs]
    actions = {}
    events = [[] for _ in jobs]
    t = 0
    period = bundle.period
    if args.lag >= period:
        raise ValueError("Delay must fit the execution period")
    while not env.is_episode_end():
        active = env.get_running_env_idx_list()
        if not active:
            break
        if t % period == 0:
            env.obs_manager.render_for_capture()
            obs = env.obs_manager.get_obs(env_idx_list=active)
            for i in active:
                rgb, q, sentence = observation(obs[i])
                cmd, event = agents[i].propose(rgb, q, sentence)
                lag = jobs[i][2] if t == 8 * period else 0
                if lag:
                    cmd = np.concatenate((np.repeat(q[None], lag, axis=0), cmd[:-lag]))
                actions[i] = cmd
                events[i].append(event | {"delay": lag})
        env.take_action_batch(
            [joint_action(actions[i][t % period]) for i in active], active
        )
        t += 1
    if env.unstable_envs:
        raise RuntimeError(f"Unstable simulation {env.unstable_envs}")
    success = [bool(a and b) for a, b in zip(env.end_flag, env.success, strict=True)]
    scores = env.reward_manager.get_score(reward_lst=list(map(float, success)))
    for i, job in enumerate(jobs):
        count = int(env.take_action_cnt[i])
        if count <= 0 or (not env.end_flag[i] and count < env.step_lim):
            raise RuntimeError("Truncated native episode")
        write(
            args,
            job,
            {
                "steps": count,
                "success": success[i],
                "score": 100.0 if success[i] else float(scores[i]),
                "checkpoint": bundle.info["weights_sha256"],
                "instruction": agents[i].sentence,
                "events": events[i],
            },
        )
