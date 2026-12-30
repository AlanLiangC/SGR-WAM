"""Cross-replay archived controls under native physics. No policy or expert is run here."""

import argparse
from pathlib import Path

import numpy as np

from ..robotwin.scene import save, sha
from ..robotwin.simulator import init
from .scenes import actuate, raw, read, reopen


def play(source, root, task, start, candidate, robot):
    target = root / "cross" / task / str(start)
    target.mkdir(exist_ok=True, parents=True)
    result = target / f"{candidate}.json"
    scene = source / "scenes/clean" / task / str(start)
    path = source / "eval/release/clean/normal" / f"{task}-{candidate}.npy"
    trace = read(path.with_suffix(".json"))
    commands = np.load(path)
    if (trace["task"], trace["start"], trace["branch"]) != (task, candidate, "normal"):
        raise ValueError("Trace ID mismatch")
    if commands.shape != (trace["steps"], 14) or not np.isfinite(commands).all():
        raise ValueError("Bad command log")
    sig = sha(commands.tobytes())
    if result.exists():
        row = read(result)
        if row["action"] != sig or row["rgb"] != read(scene / "scene.json")["rgb"]:
            raise ValueError("Stale result")
        return robot
    # A new task instance per cell also resets task-specific Python judge latches.
    env, state = reopen(scene, robot)
    try:
        if state["initial"]["q"] != trace["initial"]["q"]:
            raise ValueError("Unequal starting joint targets")
        if start == candidate:
            if state["rgb"] != trace["rgb"] or state["seed"] != trace["seed"]:
                raise ValueError("Diagonal start changed")
            np.save(target / "rgb.npy", raw(env))
        for k, command in enumerate(commands[: state["limit"]], 1):
            actuate(env, command)
            if env.eval_success:
                break
        row = {
            "task": task,
            "start": start,
            "candidate": candidate,
            "seed": state["seed"],
            "action": sig,
            "rgb": state["rgb"],
            "q": state["initial"]["q"],
            "success": bool(env.eval_success),
            "steps": k,
            "source_success": trace["success"],
            "source_steps": len(commands),
        }
        save(result, row)
        print(task, start, candidate, row["success"], k, flush=True)
        return env.robot
    finally:
        env.close_env(clear_cache=True)


def dev_view(root, scene, robot):
    task, start = scene.parent.parent.name, scene.parent.name
    target = root / "dev" / task / start / "rgb.npy"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        env, _ = reopen(scene.parent, robot)
        try:
            np.save(target, raw(env))
            robot = env.robot
        finally:
            env.close_env(clear_cache=True)
    if sha(np.load(target).tobytes()) != read(scene)["rgb"]:
        raise ValueError("Changed development view")
    return robot


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("runs/generalization"))
    p.add_argument("--root", type=Path, default=Path("runs/binding"))
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    p.add_argument(
        "--dev",
        action="store_true",
        help="Recover the other policies' shared first frames",
    )
    args = p.parse_args()
    root, source = args.root.resolve(), args.source.resolve()
    tasks = read(Path("cache/rt50/index.json"))["tasks"]
    starts = [1270000 + 100 * i for i in range(4)]
    jobs = [
        (t, s, starts[(i + offset) % 4])
        for offset in (0, 1, 2, 3)
        for t in tasks
        for i, s in enumerate(starts)
    ]
    init()
    robot = None
    if args.dev:
        paths = sorted((source / "scenes/dev").glob("*/*/scene.json"))
        for path in paths[args.shard :: args.world]:
            robot = dev_view(root, path, robot)
        return
    for job in jobs[args.shard :: args.world]:
        robot = play(source, root, *job, robot)


if __name__ == "__main__":
    main()
