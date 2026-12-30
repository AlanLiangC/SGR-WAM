"""Native RoboTwin rollouts on predetermined starts. Share one frozen WAM per GPU."""

import argparse
import fcntl
import gc
import subprocess
import sys
import time
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path

import cv2
import numpy as np

from ..large.replay import video
from ..robotwin.scene import heights, save, sha
from ..robotwin.simulator import init, joints, observe
from . import RELEASE, manifest_hash
from .contact import Pulse, StuckOpen
from .scenes import actuate, cohort, location, raw, read, reopen


def rollout(env, scene, request, branch):
    """The policy process sees a string first, then three RGB views and q targets."""
    weight = request(scene["instruction"])
    h = heights(env)
    events, commands, frames, trace, observed = [], [], [], [], []
    pulse = Pulse() if branch == "pulse" else None
    delay = StuckOpen() if branch == "delay" else None
    requested = []
    limit = int(env.step_lim)
    training = scene["split"] == "train"
    try:
        while not env.eval_success and len(commands) < limit:
            observe(env)
            rgb, q = raw(env), joints(env)
            if not commands and sha(rgb.tobytes()) != scene["rgb"]:
                raise ValueError("Changed first observation at policy boundary")
            frames.append(resize(rgb))
            observed.append(q)
            block, event = request((rgb, q))
            if block.shape != (8, 14) or not np.isfinite(block).all():
                raise RuntimeError("Invalid commands")
            if event["step"] != len(commands):
                raise RuntimeError("Wrong control period")
            events.append(event)
            for a in block:
                i = len(commands)
                if pulse:
                    pulse.before(env, i, a)
                if delay:
                    requested.append(a.copy())
                    a = delay.apply(i, a)
                actuate(env, a)
                commands.append(a.copy())
                if pulse:
                    pulse.after(i)
                trace.append((heights(env) - h).tolist())
                if env.eval_success or len(commands) == limit:
                    break
    finally:
        if pulse:
            pulse.restore(len(commands))
    if not commands or len(commands) != env.take_action_cnt:
        raise RuntimeError("Unexpected termination")
    observe(env)
    frames.append(resize(raw(env)))
    data = {
        "q": np.stack(observed),
        "dz": np.array(trace),
        "commands": np.stack(commands),
    }
    if training:
        data["rgb"] = np.stack(frames)
    if delay:
        data["requested"] = np.stack(requested)
    row = {
        k: scene[k]
        for k in (
            "split",
            "task",
            "seed",
            "start",
            "transfer",
            "language",
            "instruction",
            "expert_success",
            "limit",
            "rgb",
            "initial",
        )
    }
    row.update(
        branch=branch,
        time=time.time(),
        steps=len(commands),
        success=bool(env.eval_success),
        pulse=[pulse.start, pulse.stop] if pulse else None,
        events=events,
        weights=weight,
        delay=[delay.start, delay.stop] if delay else None,
        interventions=sum(e["retry"] for e in events),
        commands=sha(data["commands"].tobytes()),
    )
    return row, data, frames


def resize(rgb):
    return np.stack(
        [cv2.resize(x, (320, 240), interpolation=cv2.INTER_AREA) for x in rgb]
    )


def complete(stem, scene, tag, weight, branch, signature):
    path = stem.with_suffix(".json")
    if not path.exists():
        return False
    row = read(path)
    if (
        row["tag"] != tag
        or row["branch"] != branch
        or row["weights"] != weight
        or row.get("signature", RELEASE) != signature
        or any(
            row[k] != scene[k]
            for k in ("seed", "task", "instruction", "rgb", "initial")
        )
    ):
        raise ValueError(f"Changed evaluation configuration: {path}")
    if sha(np.load(stem.with_suffix(".npy")).tobytes()) != row["commands"]:
        raise ValueError("Damaged command log")
    if not stem.with_suffix(".npz").is_file() or (
        scene["split"] != "train" and not stem.with_suffix(".mp4").is_file()
    ):
        raise FileNotFoundError(stem)
    return True


def work(args):
    """Try local jobs first. A pooled worker can pick up unfinished scenes on any shard."""
    jobs = [job for split in args.split for job in cohort(split)][
        args.offset : args.count
    ]
    groups = [jobs[args.shard :: args.world]]
    if args.pooled:
        groups.append([j for i, j in enumerate(jobs) if i % args.world != args.shard])
    for group in groups:
        for job in group:
            branches = args.branches
            if args.test_delay and job["split"] == "test":
                branches = [*branches, "delay"]
            for branch in branches:
                yield job, branch


def pending(args):
    """Hold the per-episode lock through the atomic publication of its JSON record."""
    root = args.root.resolve()
    out = root / "eval" / args.tag
    info = read(args.model / "policy.json") if args.model else None
    weight = info["weights_sha256"] if info else RELEASE
    signature = manifest_hash(info) if info else RELEASE
    for job, branch in work(args):
        source = location(root, job)
        stem = out / job["split"] / branch / f"{job['task']}-{job['start']}"
        if args.pooled and stem.with_suffix(".json").is_file():
            # The parent validates pre-existing records before launching the workers.
            continue
        scene = read(source / "scene.json")
        if any(scene[k] != v for k, v in job.items()):
            raise ValueError("Wrong reference")
        stem.parent.mkdir(exist_ok=True, parents=True)
        item = (stem, source, job, branch, weight, signature)
        if not args.pooled:
            if not complete(stem, scene, args.tag, weight, branch, signature):
                yield item
            continue
        lock = root / "leases" / stem.relative_to(root / "eval")
        lock.parent.mkdir(exist_ok=True, parents=True)
        with lock.with_suffix(".lock").open("a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if not complete(stem, scene, args.tag, weight, branch, signature):
                yield item


def evaluate(args, request):
    robot = None
    for stem, source, job, branch, weight, signature in pending(args):
        if robot is None:
            init()
        print("Start", stem, flush=True)
        env, scene = reopen(source, robot)
        try:
            row, data, frames = rollout(env, scene, request, branch)
            if row["weights"] != weight:
                raise ValueError("Unexpected policy")
            row["tag"] = args.tag
            row["signature"] = signature
            np.save(stem.with_suffix(".npy"), data.pop("commands"))
            np.savez(stem.with_suffix(".npz"), **data)
            if job["split"] != "train":
                video(stem.with_suffix(".mp4"), np.stack(frames), 6.25)
            save(stem.with_suffix(".json"), row)
            print(
                "Episode",
                args.tag,
                branch,
                stem.name,
                row["success"],
                row["steps"],
                row["interventions"],
                flush=True,
            )
        finally:
            robot = env.robot
            env.close_env(clear_cache=True)
            del env
            gc.collect()


def group(args, *, client_module=None):
    # Only the proposal model and read-only activation caches are shared by lanes.
    pairs = [Pipe() for _ in range(args.lanes)]
    handles = [b.fileno() for a, b in pairs]
    cmd = ["bash", "scripts/feedback_wam.sh", "policy", "--fd", *map(str, handles)]
    if args.model:
        cmd.extend(["--model", str(args.model.resolve())])
    processes = []
    try:
        processes.append(subprocess.Popen(cmd, pass_fds=handles))
        for lane, (client, server) in enumerate(pairs):
            server.close()
            h = client.fileno()
            p = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    client_module or __spec__.name,
                    *sys.argv[1:],
                    "--shard",
                    str(args.shard * args.lanes + lane),
                    "--world",
                    str(args.world * args.lanes),
                    "--client",
                    str(h),
                ],
                pass_fds=[h],
            )
            processes.append(p)
            client.close()
        codes = [p.wait() for p in reversed(processes)]
        if any(codes):
            raise RuntimeError(f"Simulator or policy exited with {codes}")
    finally:
        for a, b in pairs:
            a.close()
            b.close()
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=Path("runs/feedback"), type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--tag", default="release")
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--count", type=int)
    p.add_argument("--lanes", type=int, default=2)
    p.add_argument(
        "--pooled",
        action="store_true",
        help="Let idle simulator lanes take unstarted episodes",
    )
    p.add_argument(
        "--test-delay",
        action="store_true",
        help="Add the delay condition only for the separate test split",
    )
    p.add_argument("--split", nargs="+", required=True)
    p.add_argument(
        "--branches",
        nargs="+",
        choices=("normal", "pulse", "delay"),
        default=["normal", "pulse"],
    )
    p.add_argument("--client", type=int)
    args = p.parse_args()
    if (args.tag == "release") != (args.model is None):
        p.error("Specify a distinct --tag for the selected model")
    if "delay" in args.branches and args.split != ["test"]:
        p.error("The delayed close is a test-only intervention")
    if args.test_delay and (args.branches != ["normal"] or "test" not in args.split):
        p.error("Use --test-delay with --branches normal and a test split")
    if not args.tag or any(
        c not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for c in args.tag
    ):
        p.error("Invalid tag")
    if args.lanes < 1 or not 0 <= args.shard < args.world or args.offset < 0:
        p.error("Invalid simulator shard")
    if args.client is None:
        if args.pooled:
            info = read(args.model / "policy.json") if args.model else None
            signature = manifest_hash(info) if info else RELEASE
            weight = info["weights_sha256"] if info else RELEASE
            todo = False
            for job, branch in work(args):
                stem = (
                    args.root
                    / "eval"
                    / args.tag
                    / job["split"]
                    / branch
                    / f"{job['task']}-{job['start']}"
                )
                if not stem.with_suffix(".json").is_file():
                    todo = True
                    continue
                complete(
                    stem,
                    read(location(args.root, job) / "scene.json"),
                    args.tag,
                    weight,
                    branch,
                    signature,
                )
            if not todo:
                return
        return group(args)
    with Connection(args.client) as channel:

        def request(x):
            channel.send(x)
            if not channel.poll(360):
                raise TimeoutError("Missing prediction")
            return channel.recv()

        evaluate(args, request)
        channel.send(None)


if __name__ == "__main__":
    main()
