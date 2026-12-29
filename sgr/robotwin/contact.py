"""Collect physically paired continuation and recovery actions with identical qpos prefixes."""

import argparse
import json
from pathlib import Path

import numpy as np

from .recovery import closing, execute, segment, slip
from .scene import heights, measure_reset, restore, save, sha, state
from .simulator import init, setup


def collect(root):
    if root.parents[1].name != "train":
        raise ValueError("Contact augmentation uses only training scenes")
    src = json.loads((root / "expert.json").read_text())
    task, seed = src["task"], src["seed"]
    with np.load(root / "initial.npz") as z:
        initial = {k: z[k] for k in src["initial"]}
    with np.load(root / "expert.npz") as z:
        times = np.flatnonzero(z["dz"].max(1) >= 0.02)
    if not len(times):
        raise ValueError("No measured lift on this demonstration")
    plan = np.load(root / "plan.npy")
    begin, _, cols = closing(plan)
    env = setup(task, seed)
    try:
        env.set_instruction(instruction=src["instruction"])
        measure_reset(env, (initial["physics"].tobytes(), initial["q"]), initial)
        base = heights(env)
        execute(env, plan[:begin])
        anchor = state(env)
        for cut in sorted({int(times[0]), int(times[-1])}):
            dest = root / "contact" / str(cut)
            if (dest / "pair.json").exists():
                continue
            dest.mkdir(exist_ok=True, parents=True)
            restore(env, anchor)
            execute(env, plan[begin:cut])
            positive = state(env)
            restore(env, anchor)
            slip(env, plan[begin:cut])
            missed = state(env)
            np.testing.assert_array_equal(positive[1], missed[1])
            if np.any(missed[1][cols] > 0.05):
                raise ValueError("Expected closed grippers")
            reverse = plan[cut - 2 : begin - 1 : -1].copy()
            reverse[:, cols] = plan[begin - 1, cols]
            retry = np.concatenate([reverse, plan[begin:]])
            cases = {}
            for name, snap, commands in [
                ("normal_continue", positive, plan[cut:]),
                ("miss_continue", missed, plan[cut:]),
                ("miss_retry", missed, retry),
            ]:
                cases[name] = segment(env, dest, name, snap, base, commands)
            save(
                dest / "pair.json",
                dict(
                    source=src["trace_sha256"],
                    cut=cut,
                    prefix_sha256=sha(plan[:cut].tobytes()),
                    cases=cases,
                ),
            )
    finally:
        env.close_env()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    folder = args.folder.resolve()
    init()
    collect(folder)
