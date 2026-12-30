"""End-to-end tracking test. Every start is run online. Only changed paths require forks."""

import argparse
import fcntl
import gc
import time
from multiprocessing.connection import Connection
from pathlib import Path

import cv2
import numpy as np

from ..large.replay import video
from ..robotwin.scene import save, sha
from ..robotwin.simulator import init
from . import RELEASE
from .branch import cohort
from .evaluate import group, rollout
from .intercept import intercept
from .pursuit import Pursuit
from .scenes import location, read, reopen

FIRST = 1310000
ROUNDS = 12


def fixed_reachable(proposal, info):
    """A displaced target can be reachable even when the undisplaced one is not."""
    try:
        intercept(proposal, info, 0.0, lift_steps=12)
    except ValueError as exc:
        if str(exc) != "No nearby solution for the requested translation":
            raise
        return False
    return True


class Online:
    """Receive only a string, current camera observations and current joint targets."""

    def __init__(self, request, mode="follow"):
        if mode not in ("release", "follow", "fixed"):
            raise ValueError("Unknown motion ablation")
        self.request = request
        self.mode = mode
        self.agent = None
        self.step = 0
        self.images = []

    def __call__(self, x):
        if isinstance(x, str):
            self.caption = sha(x.encode())
            return self.request(x)
        rgb, q = x
        if self.step in (0, 8):
            self.images.append(rgb[0].copy())
        latency = 0.0
        if self.mode != "release" and self.step == 0:
            t = time.monotonic()
            a, u = self.request({"anchor": True, "rgb": rgb, "q": q})
            if u.shape != (96, 14) or not np.isfinite(u).all():
                raise ValueError("Invalid anchor")
            a.update(
                caption=self.caption,
                q=sha(q.tobytes()),
                rgb=sha(rgb.tobytes()),
                proposal=sha(u.tobytes()),
            )
            self.agent = Pursuit(self.request, a, u, self.mode)
            latency = 1000 * (time.monotonic() - t)
        action, event = (self.agent or self.request)(x)
        if self.step == 0 and self.agent:
            event.update(signature=self.agent.anchor["signature"], anchor_ms=latency)
            event["latency_ms"] += latency
        self.step += 8
        return action, event


def episode(root, job, mode, robot, request):
    path = location(root, job)
    stem = f"{job['task']}-{job['start']}"
    out = root / "eval" / mode / stem
    out.parent.mkdir(exist_ok=True, parents=True)
    if out.with_suffix(".json").exists():
        return robot, read(out.with_suffix(".json"))
    agent = Online(request, mode)
    env, scene = reopen(path, robot)
    try:
        if any(scene[k] != v for k, v in job.items()):
            raise ValueError("Different start")
        row, data, frames = rollout(env, scene, agent, "normal")
        u = data.pop("commands")
        if row["weights"] != RELEASE or row["interventions"] > 1:
            raise ValueError("Unexpected backbone or intervention")
        row.update(tag=mode)
        data["head"] = np.stack(agent.images)
        if agent.agent is not None:
            data["anchor"] = agent.agent.proposal
            row["anchor"] = agent.agent.anchor
            if agent.agent.correction is not None:
                data["correction"] = agent.agent.correction
        np.save(out.with_suffix(".npy"), u)
        np.savez(out.with_suffix(".npz"), **data)
        video(out.with_suffix(".mp4"), np.stack(frames), 6.25)
        save(out.with_suffix(".json"), row)
        print(
            "Episode",
            mode,
            stem,
            row["success"],
            row["steps"],
            row["interventions"],
            flush=True,
        )
        return env.robot, row
    finally:
        env.close_env(clear_cache=True)
        del env
        gc.collect()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/pursuit"))
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--client", type=int)
    p.add_argument("--lanes", type=int, default=4)
    p.add_argument(
        "--repeat",
        type=int,
        default=0,
        help="Also repeat the first N non-triggered controls in each shard for parity",
    )
    p.set_defaults(model=None)
    args = p.parse_args()
    root = args.root.resolve()
    jobs = cohort(read(Path("cache/rt50/index.json"))["tasks"], FIRST, ROUNDS)
    if not all((location(root, j) / "scene.json").exists() for j in jobs):
        raise ValueError("Finish the locked cohort first")
    if args.client is None:
        return group(args, client_module=__spec__.name)
    cv2.setNumThreads(1)
    (root / "leases").mkdir(exist_ok=True)
    init()
    robot = None
    repeats = 0
    with Connection(args.client) as channel:

        def request(msg):
            channel.send(msg)
            if not channel.poll(480):
                raise TimeoutError("WAM timed out")
            return channel.recv()

        for i, subset in enumerate((jobs[args.shard :: args.world], jobs)):
            for job in subset:
                stem = f"{job['task']}-{job['start']}"
                with (root / "leases" / stem).open("a") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    robot, row = episode(root, job, "follow", robot, request)
                    if row["interventions"]:
                        robot, _ = episode(root, job, "release", robot, request)
                        with np.load(root / "eval/follow" / (stem + ".npz")) as d:
                            reachable = fixed_reachable(
                                d["anchor"], row["events"][1]["motion"]
                            )
                        if reachable:
                            robot, _ = episode(root, job, "fixed", robot, request)
                    elif not i and repeats < args.repeat:
                        robot, r = episode(root, job, "release", robot, request)
                        if any(
                            row[k] != r[k] for k in ("success", "commands", "steps")
                        ):
                            raise ValueError("Unchanged control path differs")
                        repeats += 1
        channel.send(None)


if __name__ == "__main__":
    main()
