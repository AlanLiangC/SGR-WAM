"""Fit one correction for both arms from a separate set of paired starts."""

import argparse
import fcntl
import gc
import time
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

from ..large.replay import video
from ..robotwin.scene import save, sha
from ..robotwin.simulator import init
from . import RELEASE, manifest_hash
from .branch import cohort
from .evaluate import group, rollout
from .scenes import location, read, reopen


def active(u):
    return np.ptp(u.reshape(24, 2, 7)[:, :, :6], axis=0).max(1) > 0.2


def difference(pred, truth):
    d = pred - truth
    return np.arctan2(np.sin(d), np.cos(d))


def fit(root):
    source = Path("runs/generation")
    residuals = [[], []]
    inputs = {}
    for f in sorted((source / "eval/release").glob("*.json")):
        r = read(f)
        if r["start"] not in (1280000, 1280100) or r["weights"] != RELEASE:
            raise ValueError("Wrong calibration sequence")
        scene = source / "scenes/generation" / r["task"] / str(r["start"])
        expert = read(scene / "scene.json")
        v = np.load(scene / "plan.npy")
        u = np.load(f.with_suffix(".npy"))
        if (
            sha(u.tobytes()) != r["commands"]
            or sha(v.tobytes()) != expert["plan"]
            or r["initial"] != expert["initial"]
        ):
            raise ValueError("Changed calibration data")
        inputs[f.stem] = [expert["rgb"], expert["plan"], sha(u[:24].tobytes())]
        for j, moving in enumerate(active(u[:24])):
            if moving:
                residuals[j].append(difference(u[:24, 7 * j], v[:24, 7 * j]))
    if len(inputs) != 100:
        raise ValueError("Expected the 100-start calibration set")
    model = {
        "inputs": manifest_hash(inputs),
        "n": list(map(len, residuals)),
        "bias": np.stack([np.median(x, axis=0) for x in residuals], 1).tolist(),
    }
    save(root / "center.json", model)
    print("Calibration", model["n"], model["bias"][-1], manifest_hash(model))


def center(cmd, bias):
    if cmd.shape != (24, 14) or bias.shape != (24, 2) or not np.isfinite(bias).all():
        raise ValueError("Invalid first chunk")
    u = cmd.copy()
    u[:, ::7] -= active(u)[None] * bias
    return u


class Centered:
    """Apply one correction, then reobserve the real robot throughout."""

    def __init__(self, request, model):
        self.request = request
        self.bias = np.asarray(model["bias"], np.float32)
        self.step = 0

    def __call__(self, x):
        if isinstance(x, str):
            return self.request(x)
        rgb, q = x
        k = self.step % 24
        ev = {
            "step": self.step,
            "retry": False,
            "proposed": k == 0,
            "latency_ms": 0.0,
            "euler_steps": 0,
        }
        if k == 0:
            t = time.monotonic()
            raw = self.request(
                {"candidates": 1, "step": self.step, "rgb": rgb, "q": q}
            )[0]
            self.chunk = raw
            if self.step == 0:
                self.first = raw.copy()
                self.chunk = center(raw, self.bias)
                ev["arms"] = active(raw).tolist()
            ev.update(
                candidate=sha(raw.tobytes()),
                input_rgb=sha(rgb.tobytes()),
                euler_steps=10,
                latency_ms=1000 * (time.monotonic() - t),
            )
        self.step += 8
        return self.chunk[k : k + 8], ev


def episode(root, job, source, model, robot, request):
    path = location(source, job)
    stem = f"{job['task']}-{job['start']}"
    out = root / "eval/center" / stem
    if out.with_suffix(".json").exists():
        return robot
    with (root / "leases" / stem).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return robot
        if out.with_suffix(".json").exists():
            return robot
        agent = Centered(request, model)
        env, scene = reopen(path, robot)
        try:
            row, data, frames = rollout(env, scene, agent, "normal")
            if (
                row["weights"] != RELEASE
                or row["interventions"]
                or any(scene[k] != v for k, v in job.items())
            ):
                raise ValueError("Wrong protocol")
            u = data.pop("commands")
            row.update(tag="center", signature=manifest_hash(model))
            np.save(out.with_suffix(".npy"), u)
            np.savez(out.with_suffix(".npz"), **data, first=agent.first)
            video(out.with_suffix(".mp4"), np.stack(frames), 6.25)
            save(out.with_suffix(".json"), row)
            print("Episode", stem, row["success"], row["steps"], flush=True)
            return env.robot
        finally:
            env.close_env(clear_cache=True)
            del env
            gc.collect()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/centering"))
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--client", type=int)
    p.add_argument("--lanes", type=int, default=4)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--test", action="store_true")
    p.set_defaults(model=None)
    args = p.parse_args()
    root = args.root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    if args.fit:
        return fit(root)
    if args.client is None:
        return group(args, client_module=__spec__.name)
    model = read(root / "center.json")
    source = Path("runs/field" if args.test else "runs/branch").resolve()
    jobs = cohort(
        read(Path("cache/rt50/index.json"))["tasks"], 1300000 if args.test else 1290000
    )
    (root / "eval/center").mkdir(exist_ok=True, parents=True)
    (root / "leases").mkdir(exist_ok=True)
    init()
    robot = None
    with Connection(args.client) as channel:

        def request(msg):
            channel.send(msg)
            if not channel.poll(480):
                raise TimeoutError("WAM timed out")
            return channel.recv()

        for subset in (jobs[args.shard :: args.world], jobs):
            for job in subset:
                robot = episode(root, job, source, model, robot, request)
        channel.send(None)


if __name__ == "__main__":
    main()
