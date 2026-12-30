"""Replan one approach from observed motion. Keep the native WAM clock and stop rule."""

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
from .evaluate import group, rollout
from .field import load_anchor
from .intercept import decide, intercept
from .scenes import read, reopen


class Pursuit:
    """A causal wrapper. At t=8 it can replace only the remaining 16 targets."""

    def __init__(self, request, anchor, proposal, mode="follow"):
        self.request = request
        self.anchor = anchor
        self.proposal = proposal
        self.mode = mode
        self.correction = None
        self.step = 0

    def __call__(self, x):
        if isinstance(x, str):
            if self.anchor["caption"] != sha(x.encode()):
                raise ValueError("Anchor is for a different instruction")
            return self.request(x)
        rgb, q = x
        original, e = self.request(x)
        if self.step != e["step"]:
            raise ValueError("Drifting WAM clock")
        if self.step == 0:
            if (
                sha(rgb.tobytes()) != self.anchor["rgb"]
                or sha(q.tobytes()) != self.anchor["q"]
            ):
                raise ValueError("Unexpected first frame")
            self.first = rgb[0].copy()
            e.update(anchor=self.anchor["proposal"], intent=self.anchor["inferred"])
        if self.step == 8:
            start = time.monotonic()
            info, correction = decide(self.first, rgb[0], self.proposal)
            if correction is not None:
                if self.mode == "fixed":
                    correction = intercept(self.proposal, info, 0.0, lift_steps=12)
                self.correction = correction
                e.update(
                    retry=True,
                    motion=info,
                    action=sha(correction.tobytes()),
                    current=sha(rgb[0].tobytes()),
                )
            e["latency_ms"] += 1000 * (time.monotonic() - start)
        u = (
            self.correction[self.step - 8 : self.step]
            if self.correction is not None and 8 <= self.step < 24
            else original
        )
        self.step += 8
        return u, e


def episode(root, job, mode, robot, request, dev, base):
    stem = job["stem"]
    out = root / ("dev" if dev else "eval") / mode / stem
    out.parent.mkdir(exist_ok=True, parents=True)
    if out.with_suffix(".json").exists():
        return robot
    with (root / "leases" / (mode + "-" + stem)).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return robot
        if out.with_suffix(".json").exists():
            return robot
        a, u = load_anchor(root, stem, dev)
        ctrl = Pursuit(request, a, u, mode)
        env, scene = reopen(base / a["scene"], robot)
        try:
            row, data, frames = rollout(env, scene, ctrl, "normal")
            event = row["events"][1]
            if (
                row["weights"] != RELEASE
                or row["interventions"] != 1
                or event["motion"] != job["info"]
                or event["current"] != job["current"]
                or (mode == "follow" and event["action"] != job["action"])
            ):
                raise ValueError("Different online decision")
            commands = data.pop("commands")
            if sha(commands[:8].tobytes()) != job["prefix"]:
                raise ValueError("Different prefix")
            row.update(tag=mode)
            np.save(out.with_suffix(".npy"), commands)
            np.savez(out.with_suffix(".npz"), **data)
            video(out.with_suffix(".mp4"), np.stack(frames), 6.25)
            save(out.with_suffix(".json"), row)
            print("Episode", mode, stem, row["success"], row["steps"], flush=True)
            return env.robot
        finally:
            env.close_env(clear_cache=True)
            del env
            gc.collect()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/field"))
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--client", type=int)
    p.add_argument("--lanes", type=int, default=3)
    p.add_argument("--development", action="store_true")
    p.add_argument(
        "--modes", nargs="+", choices=("fixed", "follow"), default=["follow", "fixed"]
    )
    p.set_defaults(model=None)
    args = p.parse_args()
    root = args.root.resolve()
    cases = [
        read(p)
        for p in sorted(
            (root / ("dev_flow" if args.development else "flow")).glob("*.json")
        )
    ]
    trials = [(r, mode) for r in cases if r["action"] for mode in args.modes]
    if args.client is None:
        if trials:
            return group(args, client_module=__spec__.name)
        return
    cv2.setNumThreads(1)
    base = Path.cwd()
    (root / "leases").mkdir(exist_ok=True, parents=True)
    init()
    robot = None
    with Connection(args.client) as channel:

        def request(msg):
            channel.send(msg)
            if not channel.poll(480):
                raise TimeoutError("WAM timed out")
            return channel.recv()

        for subset in (trials[args.shard :: args.world], trials):
            for item, mode in subset:
                robot = episode(
                    root, item, mode, robot, request, args.development, base
                )
        channel.send(None)


if __name__ == "__main__":
    main()
