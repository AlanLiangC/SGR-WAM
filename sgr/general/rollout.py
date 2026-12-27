"""RoboDojo-only label boundary. Nothing in the inference package imports this module."""

import json
from pathlib import Path

import numpy as np

from .data import UNKNOWN, records, validate
from .observations import joint_action, observation
from .policy import Policy


def snapshot(env, i, objective, task=None):
    """Read counters already maintained by the benchmark. Never run a predicate twice."""
    rm = env.reward_manager
    if objective == "native":
        return np.array(
            [
                -len(rm.check_list[i]),
                rm.score_completed_count[i],
                len(rm.score_achieved[i]),
                int(env.end_flag[i] and env.success[i]),
            ]
        )
    if objective == "progress":
        native = snapshot(env, i, "native")
        layout = rm.func_parser.layout_manager
        if task == "push_T":
            p, _ = layout.get_instance_pose(i, label="t")
            target, _ = layout.get_instance_pose(i, label="target_t")
            return np.r_[native, -np.linalg.norm(p[:2] - target[:2])]
        if task in ("stack_blocks", "insert_tubes", "deposit_coin"):
            return np.r_[native, snapshot(env, i, "lift")[:, 2]]
        return native
    if objective not in ("lift", "move"):
        raise ValueError(objective)
    layout = rm.func_parser.layout_manager
    names = sorted(rec["inst_name"] for rec in layout.get_layout_records(i, "Rigid"))
    if not names:
        raise ValueError(
            f"{objective} needs movable rigid bodies. Use native for this environment"
        )
    positions = []
    for name in names:
        pos, _ = layout.get_instance_pose(inst_name=name, env_idx=i)
        if hasattr(pos, "detach"):
            pos = pos.detach().cpu().numpy()
        positions.append(np.asarray(pos, dtype=float).reshape(3).copy())
    return np.stack(positions)


def outcome(start, end, objective, *, complete, task=None):
    if start.shape != end.shape or not np.isfinite([start, end]).all():
        raise ValueError("Unstable or inconsistent simulator measurement")
    if objective == "progress":
        if np.any(end[:4] > start[:4]):
            return 1
        if not complete:
            return UNKNOWN
        threshold = 0.01 if task == "push_T" else 0.03
        return int(np.any(end[4:] - start[4:] >= threshold))
    if objective == "native":
        # A recorded progress event is observed even if it terminates the episode early.
        if np.any(end > start):
            return 1
        return 0 if complete else UNKNOWN
    if not complete:
        return UNKNOWN
    if objective == "lift":
        return int(np.any((end - start)[:, 2] >= 0.03))
    if objective == "move":
        return int(np.any(np.linalg.norm(end - start, axis=-1) >= 0.03))
    raise ValueError(objective)


def delayed(action, q, lag):
    if not 0 <= lag < len(action):
        raise ValueError("Lag must be shorter than the command block")
    if lag == 0:
        return action
    return np.concatenate([np.repeat(q[None], lag, axis=0), action[:-lag]], axis=0)


def locations(args, job):
    layout, mode, lag = job
    identifier = f"s{args.seed}_l{layout:03d}_{mode}_at{args.at}_lag{lag}"
    stem = Path(args.out) / args.task / identifier
    return stem.with_suffix(".json"), stem.with_suffix(".npz")


def write_record(stem, archive, meta, windows, events):
    stem.parent.mkdir(parents=True, exist_ok=True)
    if stem.exists() or archive.exists():
        raise FileExistsError(f"Choose a new output folder for {stem}")
    if windows:
        rows = np.concatenate(windows)
        validate(rows)
        meta.update(
            positive=int((rows["y"] == 1).sum()),
            negative=int((rows["y"] == 0).sum()),
            unknown=int((rows["y"] == UNKNOWN).sum()),
        )
        with archive.with_suffix(".tmp").open("wb") as f:
            np.savez(f, metadata=json.dumps(meta, allow_nan=False), rows=rows)
        archive.with_suffix(".tmp").replace(archive)
    tmp = stem.with_suffix(".partial")
    tmp.write_text(
        json.dumps(dict(**meta, decisions=events), allow_nan=False, indent=2) + "\n"
    )
    tmp.replace(stem)


def episodes(env, args, bundle, jobs):
    """Collect fixed proposals or evaluate receding-horizon control. Never mix these logs."""
    collecting = args.mode == "collect"
    horizon = bundle.net.cfg.horizon
    period = horizon if collecting else args.replan
    if args.lag >= period:
        raise ValueError("--lag must be smaller than the execution period")
    agents = [
        Policy(
            bundle,
            mode,
            candidates=args.candidates,
            replan=period,
            steps=args.steps,
            seed=args.noise + 1000 * args.seed + layout,
            noise_scale=getattr(args, "noise_scale", None),
        )
        for layout, mode, lag in jobs
    ]
    windows = [[] for _ in jobs]
    events = [[] for _ in jobs]
    first = [None for _ in jobs]
    blocks = [None for _ in jobs]
    sentences = [None for _ in jobs]
    pending = [None for _ in jobs]
    limit = getattr(args, "max_blocks", 0) * horizon
    for job in jobs:
        if any(p.exists() for p in locations(args, job)):
            raise FileExistsError(f"Output already present for {job}")
    step = 0
    while not env.is_episode_end():
        active = env.get_running_env_idx_list()
        if not active:
            break
        offset = step % period
        if offset == 0:
            env.obs_manager.render_for_capture()
            obs = env.obs_manager.get_obs(env_idx_list=active)
            for i in active:
                rgb, q, sentence = observation(obs[i])
                if sentences[i] is not None and sentence != sentences[i]:
                    raise ValueError("Changing instructions require separate episodes")
                sentences[i] = sentence
                agent = agents[i]
                agent.tick = step
                proposal, event = agent.propose(rgb, q, sentence)
                lag = jobs[i][2] if step // period == args.at else 0
                blocks[i] = delayed(proposal, q, lag)
                event.update(delay=lag)
                events[i].append(event)
                if collecting or args.objective == "progress":
                    first[i] = snapshot(env, i, args.objective, args.task)
                if collecting:
                    row = records(1, horizon)
                    row["start"], row["rgb"], row["q"], row["action"] = (
                        step,
                        rgb,
                        q,
                        blocks[i],
                    )
                    row["teach"], row["y"] = False, UNKNOWN
                    pending[i] = row
        env.take_action_batch([joint_action(blocks[i][offset]) for i in active], active)
        step += 1
        for i in active:
            if step % period and not env.end_flag[i]:
                continue
            length = offset + 1
            events[i][-1]["executed"] = length
            if collecting or args.objective == "progress":
                end = snapshot(env, i, args.objective, args.task)
                y = outcome(
                    first[i],
                    end,
                    args.objective,
                    complete=length == period,
                    task=args.task,
                )
                events[i][-1].update(
                    observed=y, before=first[i].tolist(), after=end.tolist()
                )
            if collecting:
                pending[i]["y"] = y
                windows[i].append(pending[i])
        if collecting and limit and step >= limit:
            break
    if env.unstable_envs:
        raise RuntimeError(f"Unstable environments excluded: {env.unstable_envs}")
    finished = [
        bool(s and flag) for s, flag in zip(env.success, env.end_flag, strict=True)
    ]
    scores = env.reward_manager.get_score(reward_lst=[float(s) for s in finished])
    for i, job in enumerate(jobs):
        stem, archive = locations(args, job)
        layout, mode, lag = job
        if not events[i] or int(env.take_action_cnt[i]) != sum(
            e["executed"] for e in events[i]
        ):
            raise RuntimeError("Episode did not execute the recorded actions")
        meta = dict(
            id=stem.stem,
            task=args.task,
            instruction=sentences[i],
            seed=args.seed,
            layout=layout,
            mode=args.mode,
            objective=args.objective,
            horizon=horizon,
            executed=[e["executed"] for e in events[i]],
            noise_seed=args.noise + 1000 * args.seed + layout,
            noise_scale=agents[i].noise_scale,
            flow_steps=args.steps,
            policy=mode,
            lag=lag,
            at=args.at,
            checkpoint=bundle.info["weights_sha256"],
            steps=int(env.take_action_cnt[i]),
            truncated=not bool(env.end_flag[i]),
            success=finished[i],
            score=100.0 if finished[i] else float(scores[i]),
        )
        write_record(stem, archive, meta, windows[i], events[i])
        print(
            "Recorded",
            stem.name,
            "native success",
            meta["success"],
            "score",
            meta["score"],
            flush=True,
        )
