"""Launch the predeclared paired evaluation. No training and no case selection."""

import argparse
import hashlib
import json
import os
import queue
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOJO = Path(os.environ.get("DOJO_ROOT", ROOT.parent / "RoboDojo_AL"))
POLICIES = ("open", "world")
FAULTS = ("none", "shallow")


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(args):
    files = [
        ROOT / "sgr" / (name + ".py")
        for name in (
            "actor",
            "world",
            "policy",
            "motor",
            "faults",
            "demos",
            "sim",
            "rollout",
            "evaluation",
            "recording",
            "train",
            "benchmark",
        )
    ]
    files.extend(
        [
            ROOT / "scripts/sim.sh",
            ROOT / "docs/experiments/protocol.md",
            DOJO / "checkpoints/Adaptive/model.safetensors",
            DOJO / "web/adaptive/model.py",
            DOJO / "web/dojonet/general.py",
            DOJO / "web/dojonet/model.py",
        ]
    )
    return dict(
        task="deposit_coin",
        robot="arx_x5",
        seeds=args.seeds,
        start=args.start,
        count=args.count,
        layouts_per_batch=args.batch,
        policies=list(POLICIES),
        faults=args.faults,
        world=fingerprint(args.checkpoint / "world.safetensors"),
        actor=fingerprint(args.checkpoint / "actor.safetensors"),
        files={p.relative_to(ROOT.parent).as_posix(): fingerprint(p) for p in files},
    )


def batch_files(folder, seed, start, n, policies, faults):
    return [
        folder / f"s{seed}_{layout:02}_{mode}_{fault}"
        for layout, mode, fault in product(range(start, start + n), policies, faults)
    ]


def complete(stem, frozen):
    path = stem.with_suffix(".json")
    if not path.exists():
        return False
    d = json.loads(path.read_text())
    if (d["checkpoint"], d["actor"]) != (frozen["world"], frozen["actor"]):
        raise ValueError(f"Model changed in {path}")
    if not all(stem.with_suffix(s).is_file() for s in (".npz", ".mp4")):
        raise ValueError(f"Incomplete result {path}")
    return True


def run_worker(gpu, q, args, frozen):
    logs = args.out / "logs"
    while True:
        try:
            seed, first, n = q.get_nowait()
        except queue.Empty:
            return
        if manifest(args) != frozen:
            raise RuntimeError("Frozen model or configuration changed")
        stems = batch_files(args.out, seed, first, n, POLICIES, args.faults)
        tag = f"s{seed}_{first:02}"
        if all(complete(s, frozen) for s in stems):
            print("COMPLETE", tag, flush=True)
            continue
        if any(s.with_suffix(".json").exists() for s in stems):
            raise RuntimeError(
                f"Partial batch {tag}. Keep completed results and run the missing conditions separately."
            )
        command = [
            "bash",
            "scripts/sim.sh",
            "eval",
            str(args.out),
            "--start",
            str(first),
            "--count",
            str(n),
            "--policy",
            ",".join(POLICIES),
            "--fault",
            ",".join(args.faults),
            "--video",
            "--checkpoint",
            str(args.checkpoint),
        ]
        env = dict(os.environ, GPU=str(gpu), BATCH=str(len(stems)), SEED=str(seed))
        path = logs / f"{tag}_gpu{gpu}_{time.time_ns()}.log"
        print(datetime.now(timezone.utc).isoformat(), "START", tag, "gpu", gpu, path, flush=True)
        with path.open("wb") as log:
            proc = subprocess.Popen(
                command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                while proc.poll() is None:
                    try:
                        proc.wait(15)
                    except subprocess.TimeoutExpired:
                        if time.time() - path.stat().st_mtime > 300:
                            print("No new frames in 300 seconds", tag, flush=True)
                            proc.send_signal(signal.SIGUSR2)
                            break
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(20)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
        if not all(complete(s, frozen) for s in stems):
            raise RuntimeError(
                f"Incomplete {tag} on GPU {gpu}. Check {path} and resume with the same arguments."
            )
        print(datetime.now(timezone.utc).isoformat(), "DONE", tag, "gpu", gpu, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/coin")
    p.add_argument("--out", type=Path, default=ROOT / "runs/main")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--gpus", nargs="+", type=int, default=[0])
    p.add_argument(
        "--faults", nargs="+", choices=["none", "shallow", "slip", "delay"], default=list(FAULTS)
    )
    p.add_argument("--start", type=int, default=8)
    p.add_argument("--count", type=int, default=40)
    p.add_argument(
        "--batch", type=int, default=4, help="layouts per batch, 4 conditions each by default"
    )
    p.add_argument("--freeze-only", action="store_true")
    args = p.parse_args()
    if any(len(set(v)) != len(v) for v in (args.seeds, args.gpus, args.faults)):
        p.error("Repeated seeds, GPU indices or interventions")
    if args.start < 0 or args.count <= 0 or args.batch <= 0:
        p.error("Invalid layout range")
    args.out = args.out.resolve()
    args.checkpoint = args.checkpoint.resolve()
    (args.out / "logs").mkdir(parents=True, exist_ok=True)
    file = args.out / "freeze.json"
    frozen = manifest(args)
    if file.exists():
        if json.loads(file.read_text())["spec"] != frozen:
            p.error("Output already belongs to a different model or experiment")
    else:
        file.write_text(
            json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), spec=frozen), indent=2) + "\n"
        )
    if args.freeze_only:
        print(file)
        return
    q = queue.Queue()
    for i in range(0, args.count, args.batch):
        for seed in args.seeds:
            q.put((seed, args.start + i, min(args.batch, args.count - i)))
    with ThreadPoolExecutor(len(args.gpus)) as pool:
        jobs = [pool.submit(run_worker, gpu, q, args, frozen) for gpu in args.gpus]
        for job in jobs:
            job.result()
    print("All batches verified.")


if __name__ == "__main__":
    main()
