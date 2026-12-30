"""Offline servo diagnostics. Actual joint angles are never sent to the policy."""

import argparse
import gc
from pathlib import Path

import numpy as np

from ..robotwin.scene import sha
from ..robotwin.simulator import init, joints
from .field import load_anchor
from .scenes import actuate, read, reopen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/field"))
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    args = p.parse_args()
    root = args.root.resolve()
    out = root / "servo"
    out.mkdir(exist_ok=True)
    base = Path.cwd()
    cases = [
        r for r in read(root / "development.json") if r["stem"].endswith("-1290000")
    ]
    if len(cases) != 50:
        raise ValueError("Expected one start per task")
    init()
    robot = None
    for job in cases[args.shard :: args.world]:
        stem = job["stem"]
        file = out / (stem + ".npz")
        if file.exists():
            continue
        path = base / job["ref"]
        a, _ = load_anchor(root, stem, True)
        u = np.load(path.with_suffix(".npy"))
        if sha(u.tobytes()) != read(path)["commands"]:
            raise ValueError("Changed logged rollout")
        env, _scene = reopen(base / a["scene"], robot)
        try:
            targets, actual = [], []
            robot = env.robot
            for cmd in u[:96]:
                actuate(env, cmd)
                targets.append(joints(env))
                actual.append(
                    robot.get_left_arm_real_jointState()
                    + robot.get_right_arm_real_jointState()
                )
                if env.eval_success:
                    break
            with np.load(path.with_suffix(".npz")) as orig:
                n = min(len(targets) // 8, len(orig["q"]) - 1)
                if not np.array_equal(
                    orig["q"][1 : n + 1], np.stack(targets)[7 : 8 * n : 8]
                ):
                    raise ValueError("Replay mismatch")
            np.savez(
                file,
                targets=np.stack(targets),
                actual=np.array(actual),
                sent=u[: len(actual)],
            )
            print("Measured", stem, len(actual), flush=True)
        finally:
            env.close_env(clear_cache=True)
            del env
            gc.collect()


if __name__ == "__main__":
    main()
