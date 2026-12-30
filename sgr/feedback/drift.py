"""Post-hoc equal-duration counterfactual. No simulation state reaches either policy."""

import argparse
import gc
from pathlib import Path

import numpy as np

from ..robotwin.scene import save, sha
from ..robotwin.simulator import init, joints, setup
from .scenes import actuate, read, reopen


def positions(env):
    objects = [
        a
        for a in env.scene.get_all_actors()
        if a.get_name() not in ("wall", "ground", "table")
    ]
    return np.array([a.get_pose().p for a in objects], dtype=np.float64).reshape(-1, 3)


def prefix(env, cmd):
    check = env.check_success
    ticks = 0

    def counter(*a, **kw):
        nonlocal ticks
        ticks += 1
        return check(*a, **kw)

    env.check_success = counter
    start = positions(env)
    track = {}
    try:
        for i, u in enumerate(cmd, 1):
            actuate(env, u)
            if i % 8 == 0:
                track[i] = (ticks, positions(env) - start)
    finally:
        del env.check_success
    return track


def hold(env, track):
    """Match each physical step while commanding the original home pose."""
    start = positions(env)
    home = joints(env)
    robot = env.robot
    zero = np.zeros(6)
    ticks = 0
    comparison = []
    for i, (stop, observed) in track.items():
        for _ in range(stop - ticks):
            for j, side in enumerate(("left", "right")):
                robot.set_arm_joints(home[7 * j : 7 * j + 6], zero, side)
                robot.set_gripper(float(home[7 * j + 6]), side)
            env.scene.step()
        ticks = stop
        idle = positions(env) - start

        def mm(v):
            return round(1000 * float(np.linalg.norm(v, axis=1).max(initial=0)), 5)

        comparison.append(
            {
                "step": i,
                "ticks": stop,
                "control_mm": mm(observed),
                "idle_mm": mm(idle),
                "error_mm": mm(observed - idle),
                "control_xyz": observed.tolist(),
                "idle_xyz": idle.tolist(),
            }
        )
    return comparison


def fresh(scene, reference, robot, dest):
    """Measure an untouched native setup, before taking or restoring a snapshot."""
    from unittest.mock import patch

    from envs.robot.robot import CuroboPlanner

    row = read(scene / "scene.json")
    track = read(reference)
    times = {
        m["step"]: (m["ticks"], np.array(m["idle_xyz"])) for m in track["measurements"]
    }
    with patch.object(CuroboPlanner, "__init__", lambda self, *a, **kw: None):
        env = setup(row["task"], row["seed"], robot)
    try:
        actors = np.stack(
            [np.r_[a.get_pose().p, a.get_pose().q] for a in env.scene.get_all_actors()]
        )
        if (
            sha(actors.tobytes()) != row["initial"]["poses"]
            or sha(joints(env).tobytes()) != row["initial"]["q"]
        ):
            raise ValueError("Different native setup")
        measurements = hold(env, times)
        save(
            dest,
            {
                "seed": row["seed"],
                "trigger": track["trigger"],
                "measurements": measurements,
            },
        )
        print(
            "Fresh",
            dest.stem,
            track["trigger"],
            [(m["idle_mm"], m["error_mm"]) for m in measurements],
            flush=True,
        )
        return env.robot
    finally:
        env.close_env(clear_cache=True)
        del env
        gc.collect()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--root", type=Path, default=Path("runs/field"))
    p.add_argument("--fresh", action="store_true")
    args = p.parse_args()
    root = args.root.resolve()
    out = root / ("fresh" if args.fresh else "drift")
    out.mkdir(exist_ok=True)
    jobs = read(root / "development.json")
    triggered = {r["stem"].split("-")[0] for r in jobs if r["anticipated"]}
    items = []
    for r in jobs:
        if r["stem"].split("-")[0] not in triggered:
            continue
        a = read(root / "dev_anchor" / (r["stem"] + ".json"))
        items.append(
            (Path(a["scene"]).resolve(), Path(r["ref"]).resolve(), r["anticipated"])
        )
    init()
    robot = None
    for scene, source, flag in items[args.shard :: args.world]:
        dest = out / source.name
        if dest.exists():
            continue
        if args.fresh:
            robot = fresh(scene, root / "drift" / source.name, robot, dest)
            continue
        u = np.load(source.with_suffix(".npy"))
        if sha(u.tobytes()) != read(source)["commands"]:
            raise ValueError("Changed command history")
        env, r = reopen(scene, robot)
        try:
            trace = prefix(env, u[:32])
            with np.load(source.with_suffix(".npz")) as f:
                for t, (_, pos) in trace.items():
                    if not np.array_equal(f["dz"][t - 1][: len(pos)], pos[:, 2]):
                        raise ValueError("Replay did not reproduce")
            robot = env.robot
        finally:
            env.close_env(clear_cache=True)
            del env
            gc.collect()
        env, _ = reopen(scene, robot)
        try:
            data = hold(env, trace)
            row = {
                "task": r["task"],
                "start": r["start"],
                "trigger": flag,
                "reference": read(source)["success"],
                "timestep": float(env.scene.get_timestep()),
                "measurements": data,
            }
            save(dest, row)
            print(
                source.stem,
                flag,
                [(a["ticks"], a["idle_mm"], a["error_mm"]) for a in data],
                flush=True,
            )
            robot = env.robot
        finally:
            env.close_env(clear_cache=True)
            del env
            gc.collect()


if __name__ == "__main__":
    main()
