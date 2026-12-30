"""Paired physical replays to estimate how simultaneous grasps depend on command calibration."""

import argparse
import gc
from pathlib import Path

import numpy as np

from ..robotwin.scene import save
from ..robotwin.simulator import init
from .scenes import actuate, read, reopen
from .support import archives


def observe_close(q):
    aperture = q[:, 6::7]
    both = (aperture < 0.7).all(1)
    if not both.any():
        return None
    first = int(both.argmax())
    if first >= 120 or aperture[:first].min(initial=1.0) < 0.3:
        return None
    return first


def calibrate(cmd, mode):
    u = cmd.copy()
    if mode.startswith("floor"):
        u[:, 6::7] = np.maximum(float(mode[5:]), u[:, 6::7])
    elif mode == "firm":
        u[:, 6::7] = np.where(u[:, 6::7] < 0.55, 0.0, u[:, 6::7])
    elif mode == "smooth":
        # Use complete blocks here, just like an online policy.
        cols = np.arange(14) % 7 != 6
        for i in range(0, len(u), 24):
            x = u[i : i + 24, cols]
            y = np.pad(x, ((2, 2), (0, 0)), mode="edge")
            u[i : i + 24, cols] = (
                y[:-4] + 4 * y[1:-3] + 6 * y[2:-2] + 4 * y[3:-1] + y[4:]
            ) / 16
    else:
        raise ValueError(mode)
    return u


def examples():
    for base, path in archives():
        u = np.load(path.with_suffix(".npy"))
        at = observe_close(u[:120])
        if at is None:
            continue
        r = read(path)
        scene = base / "scenes" / r["split"] / r["task"] / str(r["start"])
        yield scene.resolve(), path.resolve(), at


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/branch"))
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument(
        "--modes", nargs="+", default=["floor0.18", "floor0.34", "firm", "smooth"]
    )
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    root = args.root.resolve()
    cases = list(examples())
    if args.quick:
        # Pilot with short, synchronized grasp-and-hold tasks only.
        meta = read(Path("cache/rt50/index.json"))
        conditions = {
            t: np.median(
                [
                    r["frames"]
                    for r in meta["episodes"]
                    if r["id"] % 20 != 19 and r["task"] == t
                ]
            )
            for t in meta["tasks"]
        }
        cases = [c for c in cases if conditions[c[0].parent.name] < 205]
    print("Cases", len(cases), sorted({s.parent.name for s, _, _ in cases}), flush=True)
    out = root / "contact"
    for mode in args.modes:
        (out / mode).mkdir(exist_ok=True, parents=True)
    init()
    robot = None
    jobs = [(s, u, n, mode) for s, u, n in cases for mode in args.modes]
    for scene, path, at, mode in jobs[args.shard :: args.world]:
        dest = out / mode / path.name
        if dest.exists():
            continue
        cmd = np.load(path.with_suffix(".npy"))
        start = 24 * (at // 24)
        changed = calibrate(cmd[start:], mode)
        env, ref = reopen(scene, robot)
        try:
            for a in np.vstack([cmd[:start], changed])[:200]:
                if env.eval_success:
                    break
                actuate(env, a)
            original = read(path)
            row = {
                "task": ref["task"],
                "start": ref["start"],
                "at": at,
                "steps": env.take_action_cnt,
                "reference": bool(original["success"] and original["steps"] <= 200),
                "found": bool(env.eval_success),
                "mode": mode,
            }
            save(dest, row)
            print(
                "Contact", mode, path.stem, row["reference"], row["found"], flush=True
            )
            robot = env.robot
        finally:
            env.close_env(clear_cache=True)
            del env
            gc.collect()


if __name__ == "__main__":
    main()
