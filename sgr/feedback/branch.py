"""Paired normal RoboTwin starts for continuation versus correction."""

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
from . import RELEASE
from .evaluate import group, rollout
from .scenes import build, read, reopen
from .support import ACQUISITION_GAP, Support

REPAIRS = ("rewind", "cue", "bridge")
PAIRED = ("rank", "other")
CASCADE = ("guard",)


def cohort(tasks, first=1290000, rounds=4):
    if len(tasks) != 50 or len(set(tasks)) != 50:
        raise ValueError("Expected RoboTwin 50")
    return [
        {
            "task": task,
            "start": start,
            "split": "branch",
            "language": "unseen",
            "transfer": False,
        }
        for start in range(first, first + 100 * rounds, 100)
        for task in tasks
    ]


def pool(actions, scale):
    # Select whole paths. Taking the median separately for each joint can
    # combine different grasp modes or even different active arms.
    z = actions / scale
    cost = np.square(z[:, None] - z[None]).mean((2, 3))
    closest = np.argsort(cost.sum(1), kind="stable")[:3]
    return actions[closest].mean(axis=0)


def risk(events, proposals, support, scale):
    """Evaluate eligibility using precisely the prefix up to the third proposal."""
    if len(proposals) < 3:
        return None
    choice = events[3]
    if choice["step"] != 24 or events[6]["step"] != 48:
        raise ValueError("Invalid segment boundary")
    if choice["confidence"] < 0.4:
        return None
    acts = proposals[2]
    chunk = pool(acts, scale) if choice["route"] == "pool" else acts[0]
    return support.evidence(choice["inferred"], chunk)


def guard_plan(root, jobs, scale):
    support = Support()
    cases = {}
    for j in jobs:
        key = f"{j['task']}-{j['start']}"
        path = root / "eval/rank" / key
        events = read(path.with_suffix(".json"))["events"][:7]
        with np.load(path.with_suffix(".npz")) as data:
            cases[key] = risk(events, data["proposals"][:3], support, scale)
    retry = [k for k, v in cases.items() if v and v["gap"] >= ACQUISITION_GAP]
    save(
        root / "guard.json",
        {"threshold": ACQUISITION_GAP, "retry": retry, "scores": cases},
    )
    print("Eligible prefixes", len(retry), "/", len(cases))


class Controller:
    def __init__(self, request, tag, scale, task, support, root):
        self.request = request
        self.tag = tag
        self.scale = scale
        self.step = 0
        self.images = []
        self.proposals = []
        self.states = []
        self.task = task if tag in REPAIRS else None
        self.root = root
        self.use_pool = tag == "pool"
        self.support = support
        self.override = None
        self.buffer = []
        self.inferred = None
        self.confident = False

    def __call__(self, x):
        if isinstance(x, str):
            return self.request(x)
        rgb, q = x
        step = self.step
        self.step += 8
        k = step % 24
        event = {
            "step": step,
            "proposed": k == 0,
            "retry": False,
            "latency_ms": 0.0,
            "euler_steps": 0,
        }
        if k == 0:
            begin = time.monotonic()
            compare = self.tag in PAIRED + CASCADE and step == 24
            n = 5 if compare or (self.use_pool and step) else 1
            if self.override is not None and len(self.override):
                self.chunk = self.override[:24]
                self.override = self.override[24:]
                n = 0
                acts = self.chunk[None]
                event["proposed"] = False
            else:
                acts = self.request({"candidates": n, "step": step, "rgb": rgb, "q": q})
                self.chunk = acts[0] if n == 1 else pool(acts, self.scale)
            if acts.shape != (max(1, n), 24, 14) or not np.isfinite(acts).all():
                raise ValueError("Invalid proposals")
            if step <= 96:
                self.images.append(rgb.copy())
            self.states.append(q.copy())
            if compare:
                options = np.stack(
                    [
                        np.vstack([self.buffer[0], choice])
                        for choice in (acts[0], self.chunk)
                    ]
                )
                decision = self.request(
                    {
                        "rank": str(self.root),
                        "rgb": self.images[:2],
                        "q": np.stack(self.states),
                        "options": options,
                    }
                )
                self.use_pool = decision["select_pool"] != (self.tag == "other")
                self.inferred = decision["inferred"]
                self.confident = decision["confidence"] >= 0.4
                self.chunk = options[int(self.use_pool), 24:]
                event.update(decision)
                event["route"] = "pool" if self.use_pool else "release"
                event["options_sha"] = sha(options.tobytes())
            armed = self.tag in CASCADE and self.confident
            if (self.tag in REPAIRS or armed) and step == 48:
                task = self.inferred if armed else self.task
                evidence = self.support.evidence(task, self.chunk)
                event.update(evidence)
                if evidence["gap"] >= ACQUISITION_GAP:
                    event["retry"] = True
                    if self.tag != "rewind":
                        reply = self.request(
                            {
                                "bridge": task,
                                "rgb": self.images[:2],
                                "q": np.stack(self.states),
                            }
                        )
                        event["effective_demos"] = reply["effective"]
                    if self.tag == "bridge":
                        self.chunk = reply["path"][:24]
                        self.override = reply["path"][24:]
                    else:
                        self.chunk = np.concatenate(
                            [self.states[1][None], self.buffer[1][:-1]]
                        )[::-1].copy()
                        if self.tag in ("cue", *CASCADE):
                            event["caption"] = reply["caption"]
                            self.use_pool = False
                            self.request(reply["caption"])
            if step < 48:
                self.buffer.append(self.chunk)
            self.proposals.append(np.broadcast_to(acts, (5, 24, 14)))
            event.update(
                input_rgb=sha(rgb.tobytes()),
                candidate=sha(acts[0].tobytes()),
                corrected=(self.use_pool and step > 0) or n == 0 or event["retry"],
                euler_steps=10 * n,
                samples=n,
                latency_ms=1000 * (time.monotonic() - begin),
            )
        return self.chunk[k : k + 8], event


def episode(root, path, tag, robot, request, scale, support):
    stem = f"{path.parent.name}-{path.name}"
    out = root / "eval" / tag / stem
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.with_suffix(".json").exists():
        return robot
    lock = root / "leases" / f"{tag}-{stem}.lock"
    with lock.open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return robot
        if out.with_suffix(".json").exists():
            return robot
        controller = Controller(request, tag, scale, path.parent.name, support, root)
        env, scene = reopen(path, robot)
        try:
            row, data, frames = rollout(env, scene, controller, "normal")
            if row["weights"] != RELEASE:
                raise ValueError("Wrong frozen model")
            commands = data.pop("commands")
            # Some archived splits store the full resized movie in rollout().
            # Retain only the uncompressed decision frames in this experiment.
            data.pop("rgb", None)
            row.update(tag=tag)
            np.save(out.with_suffix(".npy"), commands)
            np.savez(
                out.with_suffix(".npz"),
                **data,
                rgb=np.stack(controller.images),
                proposals=np.stack(controller.proposals),
            )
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
    parser.add_argument("--root", type=Path, default=Path("runs/branch"))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--scenes", action="store_true")
    parser.add_argument("--first", type=int, default=1290000)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument(
        "--split", choices=("develop", "branch", "acquire"), default="branch"
    )
    parser.add_argument(
        "--tags",
        nargs="+",
        choices=("release", "pool", *REPAIRS, *PAIRED, *CASCADE),
        default=["release"],
    )
    parser.add_argument("--lanes", type=int, default=4)
    parser.add_argument("--client", type=int)
    parser.set_defaults(model=None)
    args = parser.parse_args()
    meta = read(Path("cache/rt50/index.json"))
    if args.rounds < 1 or (args.rounds != 4 and not args.scenes):
        parser.error("Custom cohort size is only available for scene collection")
    jobs = cohort(meta["tasks"], args.first, args.rounds)
    root = args.root.resolve()
    if args.scenes:
        init()
        robot = None
        for job in jobs[args.shard :: args.world]:
            robot = build(root, job, robot, diagnostic=True)
        return
    scale = np.asarray(meta["stats"]["q_std"], np.float32)
    if args.plan:
        return guard_plan(root, jobs, scale)
    if args.client is None:
        return group(args, client_module=__spec__.name)
    source = (
        Path("runs/generalization/scenes/clean").resolve()
        if args.split == "develop"
        else root / "scenes/branch"
    )
    paths = [
        source
        / job["task"]
        / str(job["start"] - (20000 if args.split == "develop" else 0))
        for job in jobs
    ]
    if args.split == "acquire":
        paths = [
            Path(r["scene"]).resolve()
            for r in read(root / "sources.json")
            if r["gap"] >= ACQUISITION_GAP
        ]
    support = Support() if set(args.tags) & set(REPAIRS + CASCADE) else None
    if args.tags == ["guard"]:
        # Filter by pre-decision observations and the proposed next action only.
        # Unchanged prefixes retain the exact controller and random stream.
        index = read(root / "guard.json")
        paths = [p for p in paths if f"{p.parent.name}-{p.name}" in index["retry"]]
    trials = [(p, tag) for p in paths for tag in args.tags]
    (root / "leases").mkdir(exist_ok=True)
    init()
    robot = None
    with Connection(args.client) as channel:

        def request(x):
            channel.send(x)
            if not channel.poll(480):
                raise TimeoutError("Policy request timed out")
            return channel.recv()

        for items in (trials[args.shard :: args.world], trials):
            for path, tag in items:
                robot = episode(root, path, tag, robot, request, scale, support)
        channel.send(None)


if __name__ == "__main__":
    main()
