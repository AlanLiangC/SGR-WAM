"""A local terminal-action proposal, estimated from nearby successful demonstrations."""

import argparse
import gc
from pathlib import Path

import numpy as np

from ..robotwin.scene import save, sha
from ..robotwin.simulator import init, joints, observe
from .scenes import actuate, read, reopen
from .support import archives, coordinates


class Terminal:
    def __init__(self):
        cache = Path("cache/rt50")
        meta = read(cache / "index.json")
        self.q = np.load(cache / "controls.npy", mmap_mode="r")
        self.rows = {}
        self.duration = {}
        for t in meta["tasks"]:
            bank = [
                e for e in meta["episodes"] if e["task"] == t and e["id"] % 20 != 19
            ]
            self.rows[t] = np.array([e["start"] + e["n"] - 1 for e in bank])[
                :, None
            ] - np.arange(8)
            self.duration[t] = float(np.median([e["frames"] for e in bank]))

    def eligible(self, task, history):
        n = len(history)
        if n < 120 or n % 24 or n < self.duration[task]:
            return False
        tail = np.asarray(history)[-97::8]
        return bool(np.ptp(tail, axis=0).max() < 0.2)

    def proposal(self, task, now):
        # Retrieve one nearby terminal contact from each demonstration.
        poses = self.q[self.rows[task], :14]
        diff = coordinates(poses) - coordinates(now)
        d = (diff**2).sum(-1).reshape(poses.shape[:2])
        selected = np.argsort(d.min(1))[:32]
        x = poses[selected, d.argmin(1)[selected]]
        delta = (x - now + np.pi) % (2 * np.pi) - np.pi
        delta[:, 6::7] = 0
        # Explore only the local subspace of demonstrated terminal variations.
        center = delta.mean(0)
        _, s, v = np.linalg.svd(delta - center, full_matrices=False)
        scale = np.minimum(s[:3] / np.sqrt(len(selected)), 0.08)
        base = center / max(1.0, float(np.linalg.norm(center)) / 0.09)
        anchors = [base]
        for vec in scale[:, None] * v[:3]:
            anchors.extend([base + vec, base - vec])
        anchors.append(np.zeros_like(base))
        points = now + np.stack(anchors)
        source = np.vstack([now, points[:-1]])
        return (
            np.linspace(source, points, 19, dtype=np.float32)[1:]
            .transpose(1, 0, 2)
            .reshape(-1, 14)
        )


def development(root):
    labels = {
        (r["task"], r["start"]): r["inferred"] for r in read(root / "intent.json")
    }
    policy = Terminal()
    cases = []
    for base, path in archives():
        r = read(path)
        t = labels[r["task"], r["start"]]
        u = np.load(path.with_suffix(".npy"))
        for i in range(120, len(u), 24):
            if policy.eligible(t, u[:i]):
                scene = base / "scenes" / r["split"] / r["task"] / str(r["start"])
                cases.append((scene.resolve(), path.resolve(), t, i))
                break
    return policy, cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/branch"))
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    args = p.parse_args()
    root = args.root.resolve()
    model, cases = development(root)
    out = root / "terminal"
    out.mkdir(exist_ok=True)
    robot = None
    init()
    for scene, source, t, at in cases[args.shard :: args.world]:
        dest = out / source.name
        if dest.exists():
            continue
        cmd = np.load(source.with_suffix(".npy"))
        env, ref = reopen(scene, robot)
        try:
            for a in cmd[:at]:
                actuate(env, a)
            if env.take_action_cnt != at or env.eval_success:
                raise ValueError("Replayed prefix terminated unexpectedly")
            observe(env)
            q = joints(env)
            trial = model.proposal(t, q)
            for a in trial:
                if env.eval_success or env.take_action_cnt >= env.step_lim:
                    break
                actuate(env, a)
            row = {
                "task": ref["task"],
                "start": ref["start"],
                "inferred": t,
                "at": at,
                "steps": env.take_action_cnt,
                "reference": read(source)["success"],
                "found": bool(env.eval_success),
                "prefix": sha(cmd[:at].tobytes()),
            }
            save(dest, row)
            print("Probe", source.stem, row["reference"], row["found"], flush=True)
            robot = env.robot
        finally:
            env.close_env(clear_cache=True)
            del env
            gc.collect()


if __name__ == "__main__":
    main()
