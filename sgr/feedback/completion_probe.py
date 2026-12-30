"""Short controlled tests on the 200-start development subset, before selecting a retry."""

import argparse
import gc
from pathlib import Path

import numpy as np

from ..robotwin.scene import heights, save, sha
from ..robotwin.simulator import init, joints
from .completion import Completion, correction, stalled
from .native import parameters
from .scenes import actuate, read, reopen_native
from .terminal import Terminal


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--root", type=Path, default=Path("runs/completion"))
    args = p.parse_args()
    root = args.root.resolve()
    folder = Path("runs/native/eval/calibrated")
    source = Path("runs/field/scenes/branch").resolve()
    _, bias = parameters(Path("runs/centering"))
    bank = Completion()
    terminal = Terminal()
    jobs = []
    for f in sorted(folder.glob("*-130*.json")):
        r = read(f)
        if r["opening"] != "direct" or r["start"] not in range(1300000, 1300400, 100):
            raise ValueError("Only direct dev trajectories are allowed")
        cmd = np.load(f.with_suffix(".npy"))
        k = r["anchor"]["inferred"]
        at = stalled(cmd, bank.due[k])
        if at is None or at >= len(cmd):
            continue
        if sha(cmd.tobytes()) != r["commands"]:
            raise ValueError("Wrong history")
        history = cmd[:at]
        path = source / r["task"] / str(r["start"])
        with np.load(f.with_suffix(".npz")) as d:
            dz = d["dz"][:at]
        for tag, plan in [
            ("continuation", bank.plan(k, history)),
            ("terminal", terminal.proposal(k, cmd[at - 1])),
            ("reacquire", correction(history, bias[-1])),
        ]:
            if plan is None or np.allclose(plan, cmd[at - 1]):
                continue
            out = root / "pilot" / tag / f.name
            jobs.append((path, r, history, dz, out, plan))
    print("Jobs", len(jobs), flush=True)
    init()
    robot = None
    for path, r, prior, dz, out, plan in jobs[args.shard :: args.world]:
        if out.exists():
            continue
        out.parent.mkdir(exist_ok=True, parents=True)
        env, scene = reopen_native(path, robot)
        try:
            if any(scene[k] != r[k] for k in ("seed", "initial", "rgb", "instruction")):
                raise ValueError("Different starting conditions")
            z = heights(env)
            track = []
            for u in prior:
                actuate(env, u)
                track.append(heights(env) - z)
            if env.eval_success or not np.array_equal(track, dz):
                raise ValueError("Different prefix outcome")
            q = joints(env)
            for u in plan:
                actuate(env, u)
                if env.eval_success or env.take_action_cnt >= env.step_lim:
                    break
            record = {
                "at": len(prior),
                "after": env.take_action_cnt,
                "steps": len(plan),
                "hit": bool(env.eval_success),
                "prefix": sha(prior.tobytes()),
                "q": sha(q.tobytes()),
                "plan": sha(plan.tobytes()),
            }
            save(out, record)
            print("Probe", out.parent.name, out.stem, record["hit"], flush=True)
            robot = env.robot
        finally:
            env.close_env(clear_cache=True)
            del env
            gc.collect()


if __name__ == "__main__":
    main()
