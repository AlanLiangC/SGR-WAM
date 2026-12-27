"""Run the independent placement extension, resuming only fully recorded groups."""

import argparse
import json
import os
import queue
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from .benchmark import ROOT, fingerprint
from .placement_sim import jobs_for, stem


def frozen(args):
    original = json.loads((ROOT / "results/main/freeze.json").read_text())["spec"]
    extra = [
        "SGR-WAM/" + path
        for path in (
            "sgr/placement.py",
            "sgr/placement_sim.py",
            "scripts/place.sh",
            "docs/experiments/placement.md",
        )
    ]
    files = {
        name: fingerprint(ROOT.parent / name) for name in [*original["files"], *extra]
    }
    if any(files[f] != v for f, v in original["files"].items()):
        raise ValueError("Shared primitives differ from the main study")
    for key in ("world", "actor"):
        if original[key] != fingerprint(ROOT / f"checkpoints/coin/{key}.safetensors"):
            raise ValueError(f"Shared {key} changed")
    return dict(
        mode=args.mode,
        seeds=args.seeds,
        start=args.start,
        count=args.count,
        groups_per_batch=args.batch,
        files=files,
        actor=original["actor"],
        world=original["world"],
        head=None
        if args.mode == "collect"
        else fingerprint(args.head / "place.safetensors"),
    )


def paths(args, seed, first, count):
    return [
        stem(args.out, args.mode, seed, *j)
        for j in jobs_for(args.mode, seed, first, count)
    ]


def complete(path, spec):
    if not path.with_suffix(".json").is_file():
        return False
    info = json.loads(path.with_suffix(".json").read_text())
    if (info["checkpoint"], info["actor"], info["head"]) != (
        spec["world"],
        spec["actor"],
        spec["head"],
    ):
        raise RuntimeError(f"Wrong checkpoint in {path}")
    suffixes = (".npz", ".mp4") if spec["mode"] == "eval" else (".npz",)
    if any(not path.with_suffix(s).is_file() for s in suffixes):
        raise FileNotFoundError(f"Missing trace for {path}")
    return True


def worker(gpu, work, args, spec):
    while True:
        try:
            seed, start, count = work.get_nowait()
        except queue.Empty:
            return
        if frozen(args) != spec:
            raise RuntimeError("Weights or source changed")
        todo = paths(args, seed, start, count)
        log = args.out / "logs" / f"s{seed}_{start:04}_gpu{gpu}_{time.time_ns()}.log"
        cmd = [
            "bash",
            "scripts/place.sh",
            args.mode,
            str(args.out),
            "--start",
            str(start),
            "--count",
            str(count),
            "--head",
            str(args.head),
        ]
        size = min(args.batch, count) * (3 if args.mode == "collect" else 4)
        env = dict(os.environ, GPU=str(gpu), BATCH=str(size), SEED=str(seed))
        print(
            datetime.now(timezone.utc).isoformat(),
            "START",
            gpu,
            seed,
            start,
            count,
            log.name,
            flush=True,
        )
        with log.open("wb") as f:
            proc = subprocess.Popen(
                cmd,
                cwd=ROOT,
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                while proc.poll() is None:
                    try:
                        proc.wait(10)
                    except subprocess.TimeoutExpired:
                        if time.time() - log.stat().st_mtime > 300:
                            print("No kit progress", log, flush=True)
                            break
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(20)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
        if not all(complete(p, spec) for p in todo):
            raise RuntimeError(f"Missing data for seed {seed} group {start}. See {log}")
        print(
            datetime.now(timezone.utc).isoformat(),
            "DONE",
            gpu,
            seed,
            start,
            count,
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["collect", "eval"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--head", type=Path, default=ROOT / "checkpoints/place")
    parser.add_argument("--gpus", type=int, nargs="+", default=[0])
    parser.add_argument(
        "--batch", type=int, default=4, help="Groups per simulator batch"
    )
    parser.add_argument(
        "--groups",
        type=int,
        default=240,
        help="New random layouts for training and validation",
    )
    parser.add_argument("--batches-per-process", type=int, default=4)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    collect = args.mode == "collect"
    if (
        len(set(args.gpus)) != len(args.gpus)
        or min(args.batch, args.batches_per_process, args.groups) < 1
    ):
        parser.error("Invalid GPU list, batch size or number of groups")
    args.seeds = [0] if collect else [0, 1, 2]
    args.start = 0 if collect else 48
    args.count = args.groups if collect else 12
    args.out = (
        args.out or ROOT / ("runs/place_train" if collect else "runs/placement")
    ).resolve()
    args.head = args.head.resolve()
    (args.out / "logs").mkdir(exist_ok=True, parents=True)
    spec = frozen(args)
    file = args.out / "freeze.json"
    if file.exists():
        if json.loads(file.read_text())["spec"] != spec:
            raise RuntimeError("Output directory belongs to another run")
    else:
        file.write_text(
            json.dumps(
                dict(utc=datetime.now(timezone.utc).isoformat(), spec=spec), indent=2
            )
            + "\n"
        )
    if args.freeze_only:
        print(file)
        return
    jobs = queue.Queue()
    end = args.start + args.count
    for seed in args.seeds:
        first = args.start
        while first < end:
            count = 0
            for j in range(
                first,
                min(end, first + args.batch * args.batches_per_process),
                args.batch,
            ):
                n = min(args.batch, end - j)
                if count and n != args.batch:
                    break
                items = [complete(p, spec) for p in paths(args, seed, j, n)]
                if all(items):
                    break
                if any(items):
                    raise RuntimeError(
                        f"Incomplete batch at seed {seed}, index {j}. Do not overwrite completed files."
                    )
                count += n
            if count:
                jobs.put((seed, first, count))
            first += count or args.batch
    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        futures = [pool.submit(worker, g, jobs, args, spec) for g in args.gpus]
        for task in futures:
            task.result()
    for seed in args.seeds:
        if not all(
            complete(p, spec) for p in paths(args, seed, args.start, args.count)
        ):
            raise RuntimeError("Incomplete dataset")
    print("Verified all samples.", flush=True)


if __name__ == "__main__":
    main()
