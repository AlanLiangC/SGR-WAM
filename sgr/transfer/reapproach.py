"""Additional proposals for late resets, preserving original control files and split."""

import argparse
from pathlib import Path
import numpy as np
from ..large.evaluate import archived
from ..robotwin.recovery import closing, segment
from ..robotwin.scene import save
from ..robotwin.simulator import init, setup
from .contact import readback, teacher_of
from .evaluate import read


def refine(env, source, folder, row):
    task, seed = row["task"], row["seed"]
    archived(env, source, task, seed)
    plan = np.load(source / "plan.npy")
    begin, _, cols = closing(plan)
    cut = row["cut"]
    with np.load(folder / "snapshots.npz") as z:
        miss = (z["miss"].tobytes(), z["q"])
        h = z["base"]
    if readback(env, miss, h)[1] != row["miss"]:
        raise ValueError("Changed reset")
    reverse = plan[cut - 2 : begin - 1 : -1].copy()
    reverse[:, cols] = plan[begin - 1, cols]
    target = plan[max(0, begin - 18)]
    lift = plan[cut - 1].copy()
    lift[cols] = plan[begin - 1, cols]
    mid = plan[min(cut - 1, begin + 35)].copy()
    mid[cols] = lift[cols]
    approach = np.vstack(
        [
            np.linspace(lift, mid, 16),
            np.linspace(mid, target, 16),
            plan[max(0, begin - 18) :],
        ]
    )
    for name, seq in [
        ("reverse_retry", np.vstack([reverse, plan[begin:]])),
        ("above_retry", approach),
        ("home_retry", np.vstack([np.linspace(lift, plan[0], 30), plan])),
    ]:
        case = segment(env, folder, name, miss, h, seq)
        row["cases"][name] = case
        if teacher_of(row):
            break
    row["teacher"] = teacher_of(row)
    save(folder / "refined.json", row)
    print("Refined", task, seed, row["teacher"], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/transfer"))
    p.add_argument("--task", required=True)
    p.add_argument("--split", choices=["train", "test"], default="train")
    p.add_argument("--source", choices=["contacts", "late"], default="late")
    a = p.parse_args()
    root = a.root.resolve()
    init()
    robot = None
    for path in sorted((root / a.source / a.split / a.task).glob("*/pair.json")):
        row = read(path)
        if (
            teacher_of(row)
            or not row["paired"]
            or (path.parent / "refined.json").is_file()
        ):
            continue
        env = setup(a.task, row["seed"], robot)
        try:
            refine(
                env, root / "expert/train" / a.task / path.parent.name, path.parent, row
            )
        finally:
            robot = env.robot
            env.close_env(clear_cache=True)


if __name__ == "__main__":
    main()
