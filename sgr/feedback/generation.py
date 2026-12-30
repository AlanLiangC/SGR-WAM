"""Fresh scenes and fixed FastWAM continuations for the motion generation study."""

import argparse
import fcntl
import gc
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

from ..large.replay import video
from ..robotwin.scene import save, sha
from ..robotwin.simulator import init
from . import RELEASE, replan
from .evaluate import group, rollout
from .scenes import build, location, read, reopen


def cohort():
    tasks = read(Path("cache/rt50/index.json"))["tasks"]
    return [
        {
            "task": t,
            "start": s,
            "split": "generation",
            "language": "unseen",
            "transfer": False,
        }
        for s in (1280000, 1280100)
        for t in tasks
    ]


def continuation(request, prefix):
    """A prefix is committed up front. The first model proposal then uses noise seed 48."""
    if prefix is None:
        return request
    if prefix.shape != (48, 14) or not np.isfinite(prefix).all():
        raise ValueError("Invalid motion")
    offset = 0

    def act(x):
        nonlocal offset
        if isinstance(x, str):
            return request({"prompt": x, "offset": len(prefix)})
        if offset == len(prefix):
            return request(x)
        step = offset
        offset += 8
        return prefix[step:offset], {
            "step": step,
            "retry": False,
            "proposed": False,
            "generated": True,
            "euler_steps": 0,
            "latency_ms": 0.0,
        }

    return act


def episode(root, job, tag, robot, request, source=None, scenes=None):
    path = location(scenes or source or root, job)
    stem = f"{job['task']}-{job['start']}"
    out = root / "eval" / tag / stem
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.with_suffix(".json").is_file():
        return robot
    lock = root / "leases" / f"{tag}-{stem}.lock"
    with lock.open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return robot
        if out.with_suffix(".json").is_file():
            return robot
        if source is not None:
            motion = np.load(source / "prefix/attention" / f"{stem}.npy")[:24]
            controller = replan.continuation(request, motion, job["task"], tag, source)
        else:
            motion = (
                None
                if tag == "release"
                else np.load(root / "prefix" / tag / f"{stem}.npy")
            )
            controller = continuation(request, motion)
        env, scene = reopen(path, robot)
        try:
            if any(scene[k] != v for k, v in job.items()):
                raise ValueError("Changed reference")
            row, data, frames = rollout(env, scene, controller, "normal")
            commands = data.pop("commands")
            if row["weights"] != RELEASE:
                raise ValueError("Unexpected continuation")
            if motion is not None and not np.array_equal(
                commands[: len(motion)], motion[: len(commands)]
            ):
                raise ValueError("Wrong initial control")
            row.update(
                tag=tag, prefix=sha(motion.tobytes()) if motion is not None else None
            )
            np.save(out.with_suffix(".npy"), commands)
            np.savez(out.with_suffix(".npz"), **data)
            video(out.with_suffix(".mp4"), np.stack(frames), 6.25)
            save(out.with_suffix(".json"), row)
            print("Episode", tag, stem, row["success"], row["steps"], flush=True)
            return env.robot
        finally:
            env.close_env(clear_cache=True)
            del env
            gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/generation"))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--lanes", type=int, default=3)
    parser.add_argument("--client", type=int)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--replan-source", type=Path)
    parser.add_argument("--scenes-source", type=Path)
    parser.set_defaults(model=None)
    args = parser.parse_args()
    root = args.root.resolve()
    source = args.replan_source.resolve() if args.replan_source else None
    scenes = args.scenes_source.resolve() if args.scenes_source else None
    if scenes and (not args.test or source):
        parser.error("Archived starts require --test and a single scene source")
    if source and (
        not args.test or source == root or not (source / "report.json").is_file()
    ):
        parser.error("Replanning needs --test and an independent completed source run")
    jobs = cohort()
    if args.test and args.client is None:
        return group(args, client_module=__spec__.name)
    init()
    robot = None
    if not args.test:
        for job in jobs[args.shard :: args.world]:
            robot = build(root, job, robot, diagnostic=True)
        return
    (root / "leases").mkdir(exist_ok=True)
    tags = replan.TAGS if source else read(root / "calibration.json")["trials"]
    trials = [(job, tag) for job in jobs for tag in tags]
    with Connection(args.client) as channel:

        def request(x):
            channel.send(x)
            if not channel.poll(480):
                raise TimeoutError("Policy request timed out")
            return channel.recv()

        for items in (trials[args.shard :: args.world], trials):
            for job, tag in items:
                robot = episode(root, job, tag, robot, request, source, scenes)
        channel.send(None)


if __name__ == "__main__":
    main()
