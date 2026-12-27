"""Randomized 2x2 motor experiments for learning action-conditional outcomes."""

import time

import numpy as np

from .faults import Actuator
from .motor import Motor, action_dict, joints, load_motor, wrist


def episodes(env, opts):
    net = load_motor(opts.checkpoint)
    agents = [Motor(net) for _ in env.env_seeds]
    if opts.fault not in ("delay", "slip"):
        raise ValueError("Train with delay or slip and reserve shallow for evaluation")
    actuators = [Actuator(opts.fault if idx % 4 >= 2 else "none") for idx in env.env_seeds]
    traces = [dict() for _ in agents]
    indices = list(range(len(agents)))
    start = time.monotonic()
    heights = []
    for step in range(166):
        # During collection only, render the observation instants the decoder
        # actually consumes, and the frames used for supervision. Physics,
        # contacts and reward updates still run at the standard frequency.
        if step in (0, 17, 18, 63, 64, 78, 86, 91) or any(
            m.phase in (63, 64, m.boundary - 4, m.boundary - 2, m.boundary) for m in agents
        ):
            env.obs_manager.render_for_capture()
            data = env.obs_manager.get_obs(env_idx_list=indices)
        p, _ = env.reward_manager.func_parser.get_label_pose("coin0")
        heights.append(np.array(p).copy())
        actions = []
        for i, (agent, sample, idx) in enumerate(zip(agents, traces, env.env_seeds, strict=True)):
            obs = data[i]
            if step in (0, 18):
                sample[f"head{step}"] = obs["vision"]["cam_head"]["color"].copy()
            t = agent.phase
            if t in (64, 78, 86, 91) and not agent.retried:
                sample[f"wrist{int(t)}"] = wrist(obs, agent.hand)
            if t in (agent.boundary - 4, agent.boundary - 2, agent.boundary):
                key = ("second" if agent.retried else "first") + str(int(agent.boundary - t))
                sample[key] = wrist(obs, agent.hand)
                sample[key + "_q"] = joints(obs)
            if t == agent.boundary and not agent.retried:
                sample["gripper"] = obs["state"][("left", "right")[agent.hand] + "_ee_joint_state"]
                sample.update(
                    at=step,
                    hand=agent.hand,
                    state=agent.memory.numpy().copy(),
                    fault=bool(idx % 4 >= 2),
                    choice=idx % 2,
                    intervention=actuators[i].fault,
                )
                if idx % 2:
                    agent.retry()
            command = agent.act(obs)
            command = actuators[i].apply(command, step, agent.boundary, agent.hand)
            actions.append(action_dict(command))
        env.take_action_batch(actions, indices)
    for i, (sample, idx) in enumerate(zip(traces, env.env_seeds, strict=True)):
        sample["coin"] = np.stack(heights)[:, i]
        np.savez(opts.output / f"trial_{idx:06}.npz", **sample)
        print(
            "COLLECT",
            idx,
            sample["at"],
            sample["choice"],
            sample["fault"],
            np.round(sample["coin"][[0, sample["at"], -1], 2], 4),
            time.monotonic() - start,
            flush=True,
        )
