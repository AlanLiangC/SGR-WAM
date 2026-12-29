"""Create matched physical branches from preassigned seed ranges, independent of policy."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..large.evaluate import archived
from ..robotwin.recovery import closing, execute, segment, slip
from ..robotwin.scene import heights, restore, save, sha, state
from ..robotwin.simulator import CAMERAS, init, observe, setup


def partition(start):
    return "train" if start < 21700 else "dev" if start < 21900 else "test"


def teacher_of(pair):
    """Preserve recorded controls. A native success needs measurable lift, not overshoot."""
    cont = pair["cases"]["miss_continue"]
    if (
        not pair["paired"]
        or cont["success"]
        or pair["miss"]["dz"] >= 0.01
        or pair["normal"]["dz"] < 0.01
    ):
        return None
    for name, row in pair["cases"].items():
        if (
            name.endswith("_retry")
            and row["success"]
            and row["initial_sha256"] == cont["initial_sha256"]
            and row["terminal_dz"] >= min(0.03, pair["normal"]["dz"])
        ):
            return name
    return None


def readback(env, snap, h):
    restore(env, snap)
    rgb, q = observe(env)
    raw = np.stack([env.now_obs["observation"][k]["rgb"] for k in CAMERAS])
    if env.check_success():
        raise ValueError("Branch already solved")
    return raw, dict(
        physics=sha(state(env)[0]),
        q=sha(q.tobytes()),
        rgb=sha(rgb.tobytes()),
        raw=sha(raw.tobytes()),
        dz=float((heights(env) - h).max()),
    )


def bridge(plan, cut, begin, cols, offset=14, steps=12):
    # Move away from the object, then approach from the original pre-grasp pose.
    # Only a training proposal. The native simulator must verify the entire retry.
    start = max(0, begin - offset)
    motion = np.linspace(plan[cut - 1], plan[start], steps + 1, dtype=plan.dtype)[1:]
    motion[:, cols] = plan[begin - 1, cols]
    return np.vstack([motion, plan[start:]])


def collect(env, source, dest, high=False, late=False):
    control = json.loads((source / "expert.json").read_text())
    task, seed = control["task"], control["seed"]
    prompt, meta = archived(env, source, task, seed)
    env.set_instruction(instruction=prompt)
    plan = np.load(source / "plan.npy")
    begin, closed, cols = closing(plan)
    with np.load(source / "expert.npz") as z:
        dz = z["dz"].max(1)
    if len(dz) <= closed + 1 or dz[closed + 1 :].max() < 0.01:
        dest.mkdir(parents=True, exist_ok=True)
        save(
            dest / "rejected.json",
            dict(task=task, seed=seed, reason="no lift after closing"),
        )
        return
    cut = (
        len(dz) - 1
        if late
        else int(
            np.flatnonzero(
                (np.arange(len(dz)) > closed)
                & (dz >= min(0.11 if high else 0.04, dz[closed + 1 :].max()))
            )[0]
        )
    )
    if not 0 < begin <= closed < cut or dz[cut] < 0.01:
        raise ValueError("No distinct contact before success")
    print("Pair", task, seed, begin, closed, cut, flush=True)
    h = heights(env)
    execute(env, plan[:begin])
    anchor = state(env)
    normal = None
    for i in range(begin, cut):
        env.take_action(plan[i], action_type="qpos")
        if env.eval_success:
            break
        if i >= closed and (heights(env) - h).max() >= 0.01:
            normal = state(env)
            taken = i + 1
    if normal is None:
        dest.mkdir(exist_ok=True, parents=True)
        save(
            dest / "rejected.json",
            dict(task=task, seed=seed, reason="no measurable lift before success"),
        )
        print("Rejected", task, seed, flush=True)
        return
    cut = taken
    restore(env, anchor)
    slip(env, plan[begin:cut])
    miss = state(env)
    np.testing.assert_array_equal(normal[1], miss[1])
    if np.any(miss[1][cols] > 0.05):
        raise ValueError("Expected closed grippers")
    pos, ok = readback(env, normal, h)
    neg, bad = readback(env, miss, h)
    dest.mkdir(exist_ok=True, parents=True)
    np.savez(
        dest / "snapshots.npz",
        normal=np.frombuffer(normal[0], np.uint8),
        miss=np.frombuffer(miss[0], np.uint8),
        q=normal[1],
        base=h,
        normal_rgb=pos,
        miss_rgb=neg,
    )
    cases = {}
    for name, snap in [("normal_continue", normal), ("miss_continue", miss)]:
        cases[name] = segment(env, dest, name, snap, h, plan[cut:])
    paired = (
        ok["dz"] >= 0.01 and bad["dz"] < 0.01 and not cases["miss_continue"]["success"]
    )
    teacher = None
    if paired:
        for name, hold, opening in [
            ("miss_retry", 0, plan[begin - 1, cols]),
            ("wide_retry", 5, 1.0),
            ("wait_retry", 6, plan[begin - 1, cols]),
        ]:
            reverse = plan[cut - 2 : begin - 1 : -1].copy()
            prefix = np.vstack([np.repeat(plan[cut - 1 : cut], hold, axis=0), reverse])
            prefix[:, cols] = opening
            actions = np.vstack([prefix, plan[begin:]])
            if late:
                name, actions = {
                    "miss_retry": ("approach_retry", bridge(plan, cut, begin, cols)),
                    "wide_retry": ("far_retry", bridge(plan, cut, begin, cols, 23, 20)),
                    "wait_retry": (
                        "direct_retry",
                        bridge(plan, cut, begin, cols, 6, 10),
                    ),
                }[name]
            case = segment(env, dest, name, miss, h, actions)
            cases[name] = case
            # Stop proposal search once both physical and native checks pass.
            case["teacher"] = case["success"] and case["terminal_dz"] >= min(
                0.03, ok["dz"]
            )
            if case["teacher"]:
                teacher = name
                break
    record = dict(
        task=task,
        seed=seed,
        instruction=prompt,
        cut=cut,
        begin=begin,
        closed=closed,
        normal=ok,
        miss=bad,
        prefix_sha256=sha(plan[:cut].tobytes()),
        paired=paired,
        teacher=teacher,
        cases=cases,
        **meta,
    )
    save(dest / "pair.json", record)
    print("Verified", task, seed, paired, teacher, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True)
    p.add_argument("--high", action="store_true")
    p.add_argument("--late", action="store_true")
    p.add_argument("--root", type=Path, default=Path("runs/transfer"))
    p.add_argument(
        "--starts", type=int, nargs="+", default=list(range(21000, 22200, 100))
    )
    a = p.parse_args()
    root = a.root.resolve()
    init()
    robot = None
    for start in a.starts:
        for _ in range(600):
            selections = sorted(
                (root / "expert/train" / a.task).glob("*/selection.json")
            )
            match = [
                s for s in selections if json.loads(s.read_text())["start"] == start
            ]
            if match:
                break
            time.sleep(1)
        if len(match) != 1:
            raise ValueError(f"Expected one archive for {start}")
        src = match[0].parent
        dest = (
            root
            / ("late" if a.late else "high" if a.high else "contacts")
            / partition(start)
            / a.task
            / src.name
        )
        if (dest / "pair.json").exists() or (dest / "rejected.json").exists():
            continue
        env = setup(a.task, int(src.name), robot)
        try:
            collect(env, src, dest, a.high, a.late)
        finally:
            robot = env.robot
            env.close_env(clear_cache=True)


if __name__ == "__main__":
    main()
