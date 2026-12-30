"""Direct RoboTwin demo_clean starts. Fresh policy history and physics for each arm."""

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
from . import RELEASE, manifest_hash
from .branch import cohort
from .centering import active, center
from .evaluate import group, rollout
from .scenes import location, read, reopen_native

MODES = ("release", "calibrated")
SPLITS = (("field", 1300000, 4), ("pursuit", 1310000, 12))


def starts(tasks):
    return [
        (Path("runs", source).resolve(), j)
        for source, first, n in SPLITS
        for j in cohort(tasks, first, n)
    ]


def parameters(root):
    model = read(root / "center.json")
    settings = read(root / "gate.json")["config"]
    if settings["center"] != manifest_hash(model):
        raise ValueError("Changed calibration")
    return settings, np.asarray(model["bias"], np.float32)


def eligible(raw, support, cfg):
    if not np.isfinite(support) or support < 1 - 1.0e-5:
        raise ValueError("Invalid posterior support")
    reliable = np.asarray(cfg["ratios"]) >= cfg["min_ratio"]
    return bool((active(raw) & reliable).any() and support <= cfg["max_support"])


class Native:
    """Policy inputs are the language instruction, RGB and commanded joints only."""

    def __init__(self, request, mode, cfg, bias):
        if mode not in MODES:
            raise ValueError("Unknown policy")
        self.request = request
        self.mode = mode
        self.cfg = cfg
        self.bias = bias
        self.step = 0
        self.images = []
        self.applied = False

    def __call__(self, x):
        if isinstance(x, str):
            self.prompt = x
            return self.request(x)
        rgb, q = x
        if self.step in (0, 8):
            self.images.append(rgb[0].copy())
        if self.mode == "release" or self.step >= 24:
            if (
                self.step == 24
                and self.mode != "release"
                and self.request({"prompt": self.prompt, "offset": 24}) != RELEASE
            ):
                raise ValueError("Unknown continuation")
            u, event = self.request(x)
        else:
            event = {
                "step": self.step,
                "retry": False,
                "proposed": self.step == 0,
                "latency_ms": 0.0,
                "euler_steps": 0,
            }
            if self.step == 0:
                t = time.monotonic()
                self.anchor, self.proposal = self.request(
                    {"anchor": True, "rgb": rgb, "q": q}
                )
                if (
                    self.proposal.shape != (96, 14)
                    or not np.isfinite(self.proposal).all()
                ):
                    raise ValueError("Invalid spatial proposal")
                self.anchor.update(
                    rgb=sha(rgb.tobytes()),
                    q=sha(q.tobytes()),
                    caption=sha(self.prompt.encode()),
                    proposal=sha(self.proposal.tobytes()),
                )
                self.first = self.request(
                    {"candidates": 1, "step": 0, "rgb": rgb, "q": q}
                )[0]
                self.applied = eligible(self.first, self.anchor["support"], self.cfg)
                self.chunk = (
                    center(self.first, self.bias) if self.applied else self.first
                )
                event.update(
                    candidate=sha(self.first.tobytes()),
                    apply=self.applied,
                    euler_steps=10,
                    latency_ms=1000 * (time.monotonic() - t),
                )
            u = self.chunk[self.step : self.step + 8]
        self.step += 8
        return u, event


def apertures(robot):
    """Read actual finger joints for offline diagnostics. Never send these to the WAM."""
    values = []
    for side in ("left", "right"):
        entity = getattr(robot, side + "_entity")
        positions = entity.get_qpos()
        joints = entity.get_active_joints()
        lo, hi = getattr(robot, side + "_gripper_scale")
        gripper = getattr(robot, side + "_gripper")
        fingers = [
            ((positions[joints.index(j)] - offset) / scale - lo) / (hi - lo)
            for j, scale, offset in gripper
            if scale
        ]
        values.append(float(np.mean(fingers)))
    return values


def play(env, scene, agent):
    widths = []

    def record(x):
        if not isinstance(x, str):
            widths.append(apertures(env.robot))
        return agent(x)

    row, data, frames = rollout(env, scene, record, "normal")
    data.update(aperture=np.array(widths), head=np.stack(agent.images))
    return row, data, frames


def episode(root, path, job, mode, config, robot, request):
    stem = f"{job['task']}-{job['start']}"
    out = root / "eval" / mode / stem
    cfg, bias = config
    signature = RELEASE if mode == "release" else manifest_hash(cfg)
    if out.with_suffix(".json").exists():
        r = read(out.with_suffix(".json"))
        if r["signature"] != signature or r["opening"] != "direct":
            raise ValueError("Stale results")
        return robot, r
    agent = Native(request, mode, cfg, bias)
    env, scene = reopen_native(path, robot)
    try:
        if any(scene[k] != v for k, v in job.items()):
            raise ValueError("Different start")
        row, data, frames = play(env, scene, agent)
        u = data.pop("commands")
        if row["weights"] != RELEASE or row["interventions"]:
            raise ValueError("Unexpected backbone or retry")
        row.update(
            tag=mode, opening="direct", signature=signature, applied=agent.applied
        )
        if mode != "release":
            data.update(proposal=agent.proposal, first=agent.first)
            row.update(anchor=agent.anchor)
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
            row["applied"],
            flush=True,
        )
        return env.robot, row
    finally:
        # Keep only the texture/mesh cache across this pair. Each scene and
        # all PhysX bodies are still constructed from scratch via setup_demo.
        env.close_env(clear_cache=mode == MODES[-1])
        del env
        gc.collect()


def compare(a, b):
    if any(a[k] != b[k] for k in ("initial", "rgb", "instruction", "limit", "seed")):
        raise ValueError(f"Different native setup at {a['task']}-{a['start']}")
    if not b["applied"] and any(a[k] != b[k] for k in ("success", "commands", "steps")):
        raise ValueError(f"Different unchanged control at {a['task']}-{a['start']}")


def schedule(args, root, jobs, run):
    if args.client is None:
        return group(args, client_module=args.module)
    cv2.setNumThreads(1)
    (root / "leases").mkdir(exist_ok=True, parents=True)
    init()
    robot = None
    with Connection(args.client) as channel:

        def request(msg):
            channel.send(msg)
            if not channel.poll(480):
                raise TimeoutError("WAM timed out")
            return channel.recv()

        for subset in (jobs[args.shard :: args.world], jobs):
            for source, job in subset:
                stem = f"{job['task']}-{job['start']}"
                with (root / "leases" / stem).open("a") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    robot = run(source, job, robot, request)
        channel.send(None)


def arguments(doc, root, module):
    p = argparse.ArgumentParser(description=doc)
    p.add_argument("--root", type=Path, default=Path(root))
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--client", type=int)
    p.add_argument("--lanes", type=int, default=4)
    p.set_defaults(model=None, module=module)
    return p


def main():
    p = arguments(__doc__, "runs/native", __spec__.name)
    args = p.parse_args()
    root = args.root.resolve()
    config = parameters(Path("runs/centering"))
    jobs = starts(read(Path("cache/rt50/index.json"))["tasks"])
    if not all((location(base, j) / "scene.json").exists() for base, j in jobs):
        raise ValueError("Finish both cohorts first")
    for mode in MODES:
        (root / "eval" / mode).mkdir(exist_ok=True, parents=True)

    def run(source, job, robot, request):
        path = location(source, job)
        robot, a = episode(root, path, job, "release", config, robot, request)
        robot, b = episode(root, path, job, "calibrated", config, robot, request)
        compare(a, b)
        return robot

    if args.client is None and all(
        (root / "eval" / mode / f"{job['task']}-{job['start']}.json").is_file()
        for _, job in jobs
        for mode in MODES
    ):
        # Verify existing signatures and pairing without allocating a WAM.
        for source, job in jobs:
            run(source, job, None, None)
        print(f"Found {len(jobs)} pairs. Run the results stage for a full audit.")
        return

    schedule(args, root, jobs, run)


if __name__ == "__main__":
    main()
