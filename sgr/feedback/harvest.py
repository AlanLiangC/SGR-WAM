"""Branch verified training trajectories at their own first close and label return motions."""

import argparse
import gc
import time
from pathlib import Path

import numpy as np

from ..large.vision import compose
from ..robotwin.scene import heights, restore, save, sha, state
from ..robotwin.simulator import init, joints, observe
from .contact import CLOSED, LOOKBACK, PULSE, RELEASE, ContactMemory, Pulse
from .scenes import actuate, cohort, location, raw, reopen


def features(env):
    observe(env)
    return compose(raw(env))


def step(env, actions, h, *, images=False, remaining=None):
    frames, reached, commands = [], [], []
    for t, a in enumerate(actions[:remaining]):
        if env.eval_success:
            break
        if images and t < 24 and t % 8 == 0:
            frames.append((features(env), joints(env)))
        actuate(env, a)
        reached.append(float((heights(env) - h).max()))
        commands.append(a)
    return {
        "success": bool(env.eval_success),
        "steps": len(commands),
        "peak": max(reached, default=0.0),
    }, frames


def propose(origin, reference, active, duration=24):
    # This motion is only a label candidate. Every one must pass a native replay.
    x = np.linspace(origin, reference, duration + 1, dtype=np.float32)[1:]
    x[:, np.flatnonzero(active) * 7 + 6] = reference[6::7][active]
    return x


def crossed_control(env, snapshot, normal, corrected, h, remaining):
    """Change the action while preserving an intact grasp and the remaining time."""
    trials = {}
    initial = None
    for k, actions in (("nominal", normal), ("alternative", corrected)):
        restore(env, snapshot)
        start = sha(state(env)[0])
        if initial is None:
            initial = start
        if initial != start:
            raise ValueError("Unmatched intact control")
        trials[k], _ = step(env, actions, h, remaining=remaining)
    return {"initial": initial, **trials}


def advance_grasp(plan, hit, contact, lead):
    """Move only the closing gripper commands earlier. All collisions stay enabled."""
    if lead <= 0 or not (0 <= hit <= contact < len(plan)):
        raise ValueError("Invalid grasp timing")
    start = max(0, hit - lead)
    commands = plan.copy()
    active = np.flatnonzero(plan[contact, 6::7] < CLOSED) * 7 + 6
    if not len(active):
        raise ValueError("Missing active gripper")
    # For each active arm, finish closing early, then rejoin at its original close.
    at = np.minimum(np.arange(start, contact) + lead, contact)
    commands[start:contact, active] = plan[at[:, None], active]
    return start, commands


def offset_grasp(plan, hit, contact, bias):
    """Smoothly displace the approach by rotating the active arm's first joint."""
    if not (0 < abs(bias) <= 0.12 and 0 <= hit <= contact < len(plan)):
        raise ValueError("Invalid approach bias")
    arm = np.flatnonzero(plan[contact, 6::7] < CLOSED) * 7
    begin = max(0, hit - 24)
    end = min(contact + 8, len(plan))
    t = np.arange(begin, end)
    scale = np.minimum(
        np.clip((t - begin) / 12, 0, 1), np.clip((contact + 8 - t) / 8, 0, 1)
    )
    commands = plan.copy()
    commands[begin:end, arm] += (bias * (0.5 - 0.5 * np.cos(np.pi * scale)))[:, None]
    return begin, commands


def shallow_grasp(plan, contact, distance):
    """Omit the end of the approach. Blend back to the lifting pose after closure."""
    start, end = contact - distance, min(contact + 16, len(plan) - 1)
    if start < 0 or end <= contact:
        raise ValueError("Insufficient approach or lift")
    active = np.flatnonzero(plan[contact, 6::7] < CLOSED)
    commands = plan.copy()
    for arm in active:
        ids = slice(7 * arm, 7 * arm + 6)
        commands[start:contact, ids] = plan[start, ids]
        phase = np.linspace(0, 1, end - contact + 1, dtype=np.float32)[:-1, None]
        w = 0.5 - 0.5 * np.cos(np.pi * phase)
        commands[contact:end, ids] = (1 - w) * plan[start, ids] + w * plan[end, ids]
    return start, commands


def inspect(env, plan, *, crossed=False, lead=0, bias=0, shallow=0):
    if plan.ndim != 2 or plan.shape[1] != 14 or not np.isfinite(plan).all():
        raise ValueError("Invalid qpos source")
    close = np.flatnonzero(plan[:, 6::7].min(1) < CLOSED)
    eligible = bool(len(close) and close[0] >= LOOKBACK)
    if not eligible and not crossed:
        return {"rejection": "no close"}, {}
    contact = int(close[0]) if eligible else len(plan)
    hit = (
        int(np.flatnonzero(plan[:, 6::7].min(1) < RELEASE)[0])
        if eligible
        else len(plan)
    )
    begin, disturbed_plan = hit, plan
    if lead and eligible:
        begin, disturbed_plan = advance_grasp(plan, hit, contact, lead)
    if bias and eligible:
        begin, disturbed_plan = offset_grasp(plan, hit, contact, bias)
    if shallow and eligible and contact + 16 < len(plan):
        begin, disturbed_plan = shallow_grasp(plan, contact, shallow)
    first = (
        ((contact + 9 if bias else contact + 8 if lead else hit + PULSE) + 7) // 8 * 8
    )
    if shallow:
        first = (contact + 17 + 7) // 8 * 8
    if first >= len(plan) and not crossed:
        return {"rejection": "short"}, {}
    h = heights(env)
    row = {"hit": hit, "close": contact, "first": first, "labels": [], "attempts": []}
    trajectory = {}
    anchor = None
    normal, disturbed, intact = {}, {}, {}
    for t, cmd in enumerate(plan):
        if t == begin:
            anchor = state(env)
        if t % 8 == 0:
            normal[t] = (features(env), joints(env), float((heights(env) - h).max()))
            if crossed and first <= t <= first + 32 and contact < t:
                intact[t] = state(env)
        actuate(env, cmd)
        if env.eval_success:
            break
    row.update(
        native=bool(env.eval_success),
        normal_steps=t + 1,
        normal_peak=max(
            float((heights(env) - h).max()), max(v[2] for v in normal.values())
        ),
    )
    trajectory.update(
        clean_rgb=np.stack([v[0] for v in normal.values()]),
        clean_q=np.stack([v[1] for v in normal.values()]),
        clean_dz=np.array([v[2] for v in normal.values()]),
        commands=plan[: t + 1],
    )
    if not eligible or first >= len(plan):
        return dict(row, rejection="no eligible close"), trajectory
    if anchor is None or not row["native"] or row["normal_peak"] < 0.01:
        return dict(row, rejection="no verified qpos lift"), trajectory
    restore(env, anchor)
    pulse = None if lead or bias or shallow else Pulse()
    memory = ContactMemory()
    for a in plan[:begin]:
        memory.observe(a)
    snapshots = {}
    try:
        for t in range(begin, len(plan)):
            if (
                t % 8 == 0
                and contact < t <= first + 32
                and (joints(env)[6::7] < CLOSED).any()
            ):
                dz = float((heights(env) - h).max())
                if dz < 0.01 and (not (bias or shallow) or t >= first):
                    disturbed[t] = (features(env), joints(env), dz)
                    if t >= first:
                        snapshots[t] = state(env)
            if pulse:
                pulse.before(env, t, plan[t])
            actuate(env, disturbed_plan[t])
            if pulse:
                pulse.after(t)
            # The reference is the pre-contact target from the intended sequence.
            memory.observe(plan[t])
            if t == contact:
                ref = memory.reference.copy()
            if env.eval_success:
                break
    finally:
        if pulse:
            pulse.restore(t + 1)
    row.update(
        miss_steps=t + 1,
        miss_continue=bool(env.eval_success),
        pulse=[pulse.start, pulse.stop] if pulse else None,
        early_close=[begin, contact] if lead else None,
        offset=[begin, contact + 8] if bias else None,
        undershoot=[begin, contact + 16] if shallow else None,
    )
    if row["miss_continue"] or not snapshots:
        return dict(
            row, rejection="continuation succeeded or no missed contact"
        ), trajectory
    np.testing.assert_array_equal(ref, plan[contact - LOOKBACK])
    trajectory["reference"] = ref
    for i in sorted(disturbed):
        if i not in normal:
            continue
        np.testing.assert_array_equal(normal[i][1], disturbed[i][1])
        row["labels"].append(
            {"step": i, "normal": normal[i][2], "miss": disturbed[i][2]}
        )
    trajectory.update(
        miss_rgb=np.stack([v[0] for v in disturbed.values()]),
        miss_q=np.stack([v[1] for v in disturbed.values()]),
        miss_time=np.array(list(disturbed)),
    )
    for i in sorted(snapshots)[::2]:
        snapshot = snapshots[i]
        restore(env, snapshot)
        restored = sha(state(env)[0])
        prefix = propose(snapshot[1], ref, snapshot[1][6::7] < CLOSED)
        tail = plan[contact - LOOKBACK + 1 :]
        corrected = np.vstack([prefix, tail])
        remaining = max(0, int(env.step_lim) - i) if crossed else None
        result, frames = step(env, corrected, h, images=True, remaining=remaining)
        ok = (
            result["success"]
            and result["peak"] >= 0.01
            and len(frames) == 3
            and result["steps"] > 24
        )
        continuation = None
        if ok or crossed:
            restore(env, snapshot)
            if sha(state(env)[0]) != restored:
                raise RuntimeError("Changed control state")
            continuation, _ = step(env, plan[i:], h, remaining=remaining)
            ok = ok and not continuation["success"]
        details = {}
        if crossed and i in intact and remaining > 0:
            np.testing.assert_array_equal(intact[i][1], snapshot[1])
            details["intact"] = crossed_control(
                env, intact[i], plan[i:], corrected, h, remaining
            )
            details["remaining"] = remaining
        row["attempts"].append(
            dict(
                step=i,
                initial=restored,
                teacher=ok,
                continuation=continuation,
                **details,
                **result,
            )
        )
        if ok:
            if not np.array_equal(frames[0][1], disturbed[i][1]):
                raise ValueError("Changed retry qpos")
            trajectory[f"q_{i}"] = np.stack([v[1] for v in frames])
            trajectory[f"rgb_{i}"] = np.stack([v[0] for v in frames])
            trajectory[f"u_{i}"] = prefix
    return row, trajectory


def collect(root, job, robot, source, *, crossed=False, lead=0, bias=0, shallow=0):
    path = location(root, job)
    out = (
        root
        / "harvest"
        / ("shallow" if shallow else "offset" if bias else source)
        / job["task"]
        / str(job["start"])
    )
    out.mkdir(parents=True, exist_ok=True)
    if (out / "control.json").is_file():
        from .scenes import read

        prior = read(out / "control.json")
        if (
            bool(prior.get("crossed")) != crossed
            or prior.get("lead", 0) != lead
            or prior.get("bias", 0) != bias
            or prior.get("shallow", 0) != shallow
        ):
            raise ValueError("Changed recovery protocol")
        return robot
    source_file = (
        path / "scene.json"
        if source == "expert"
        else root
        / "eval"
        / source
        / "train/normal"
        / f"{job['task']}-{job['start']}.json"
    )
    due = time.monotonic() + 1800
    while not source_file.is_file():
        if time.monotonic() > due:
            raise FileNotFoundError(source_file)
        time.sleep(2)
    env, scene = reopen(path, robot)
    try:
        if scene["split"] != "train" or scene["transfer"]:
            raise ValueError("Held-out record in harvesting")
        if source == "expert":
            plan = np.load(path / "plan.npy")
            if sha(plan.tobytes()) != scene["plan"]:
                raise ValueError("Corrupt plan")
        else:
            plan = np.load(
                root
                / "eval"
                / source
                / "train/normal"
                / f"{scene['task']}-{scene['start']}.npy"
            )
        row, data = inspect(
            env, plan, crossed=crossed, lead=lead, bias=bias, shallow=shallow
        )
        if data:
            np.savez(out / "data.npz", **data)
        row.update(
            task=scene["task"],
            seed=scene["seed"],
            start=job["start"],
            rgb=scene["rgb"],
            source=source,
            crossed=crossed,
            lead=lead,
            bias=bias,
            shallow=shallow,
            plan=sha(plan.tobytes()),
            archive=sha((out / "data.npz").read_bytes()) if data else None,
        )
        save(out / "control.json", row)
        print(
            "Harvest",
            scene["task"],
            scene["seed"],
            len(row.get("labels", [])),
            sum(t["teacher"] for t in row.get("attempts", [])),
            row.get("rejection", "ok"),
            flush=True,
        )
    finally:
        env.close_env(clear_cache=True)
    return env.robot


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/feedback"))
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--count", type=int)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--source", default="expert")
    p.add_argument(
        "--early-close",
        action="store_true",
        help="Vary jaw timing in training while preserving physical contacts",
    )
    p.add_argument(
        "--offset-grasp",
        action="store_true",
        help="Vary approach with collisions on, in expert training starts only",
    )
    p.add_argument(
        "--shallow",
        action="store_true",
        help="Underreach during approach with collisions on",
    )
    p.add_argument(
        "--crossed",
        action="store_true",
        help="Try both actions from intact and missed states",
    )
    a = p.parse_args()
    if a.offset_grasp and (a.early_close or a.source != "expert"):
        p.error("Approach bias requires an unmodified expert path")
    if a.shallow and (a.offset_grasp or a.early_close or a.source != "expert"):
        p.error("Undershoot requires an unmodified expert path")
    root = a.root.resolve()
    jobs = list(cohort("train"))
    init()
    robot = None
    for job in jobs[a.offset : a.count][a.shard :: a.world]:
        lead = (8, 12, 16, 20)[job["start"] // 100 % 4] if a.early_close else 0
        bias = (
            (0.075, -0.075, 0.045, -0.045)[job["start"] // 100 % 4]
            if a.offset_grasp
            else 0
        )
        shallow = (22, 20, 18, 21)[job["start"] // 100 % 4] if a.shallow else 0
        robot = collect(
            root,
            job,
            robot,
            a.source,
            crossed=a.crossed,
            lead=lead,
            bias=bias,
            shallow=shallow,
        )
        gc.collect()


if __name__ == "__main__":
    main()
