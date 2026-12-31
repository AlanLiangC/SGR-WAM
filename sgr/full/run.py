"""Detached, resumable, one-controller evaluation over 10,000 frozen starts."""

import argparse
import fcntl
import os
import signal
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from multiprocessing import Pipe
from multiprocessing.connection import wait

from . import ROOT, RUN, key, prepare, read, write
from .records import Records


def order(cases):
    # Give an early reading on all tasks. In later passes, favor long jobs to
    # avoid stragglers while keeping a few adjacent trials on the same assets.
    def priority(c):
        t = c["trial"]
        return (
            (t + 3) // 4,
            c["limit"] if t == 0 else -c["limit"],
            c["task"],
            t,
            c["suite"],
        )

    return sorted(cases, key=priority)


class Worker:
    def __init__(self, gpu, lanes, restarts=0, done=0):
        self.gpu = gpu
        self.restarts = restarts
        self.done = done
        self.assigned = {}
        self.ticks = {}
        self.last = time.monotonic()
        self.stage = "loading"
        self.free = None
        self.link, child = Pipe()
        with (ROOT / f"log/gpu-{gpu}.log").open("a") as log:
            self.proc = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "sgr.full.worker",
                    str(child.fileno()),
                    str(lanes),
                ],
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, SGR_GPUS=gpu),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                pass_fds=(child.fileno(),),
                start_new_session=True,
            )
        child.close()

    def progress(self):
        items = [
            dict(
                task=c["task"],
                suite=c["suite"],
                trial=c["trial"],
                step=min(c["limit"], self.ticks.get(i, 0)),
                limit=c["limit"],
            )
            for i, c in self.assigned.items()
        ]
        return dict(
            gpu=self.gpu,
            state=self.stage,
            done=self.done,
            free_mib=self.free,
            retries=self.restarts,
            active=items,
        )

    def handle(self, pending, records):
        kind, *args = self.link.recv()
        self.last = time.monotonic()
        if kind == "stage":
            self.stage = args[0]
        elif kind == "progress":
            self.ticks, self.free = args
        elif kind in ("ready", "done"):
            self.stage = "running"
            lane = args[0]
            if kind == "done":
                records.commit(self.gpu, self.assigned[lane], *args[1:])
                del self.assigned[lane]
                self.done += 1
            if lane in self.assigned:
                raise ValueError("Inactive lane expected")
            self.ticks[lane] = 0
            case = pending.popleft() if pending else None
            if case:
                self.assigned[lane] = case
            self.link.send((lane, case))
        elif kind == "exit" and not self.assigned:
            if self.proc.wait(timeout=40):
                raise RuntimeError(f"GPU {self.gpu} failed at shutdown")
            self.stage = "done"
            self.link.close()
        else:
            raise ValueError(f"Unexpected worker message {kind}")

    def close(self):
        self.link.close()
        if self.stage == "done":
            return
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait()
        except ProcessLookupError:
            self.proc.wait()


def evaluate(gpus, lanes):
    started = time.time()
    pin = read(RUN / "models/best/policy.json")
    signature, cases = prepare()
    records = Records(signature, cases)
    pending = deque(c for c in order(cases) if key(c) not in records.done)
    workers = {}
    stopped = False
    last = 0

    def stop(*_):
        nonlocal stopped
        stopped = True

    def publish(state, error=None):
        nonlocal last
        summary = records.summary(
            state,
            [w.progress() for w in workers.values()],
            started,
            pin["step"],
            lanes,
            error,
        )
        write(ROOT / "progress.json", summary)
        last = time.monotonic()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        if pending:
            print(
                f"OneFlow {pin['step']} | {len(pending)} remaining | GPUs {gpus} x {lanes} environments",
                flush=True,
            )
            for gpu in gpus:
                workers[gpu] = Worker(gpu, lanes)
            publish("running")
        while active := [w for w in workers.values() if w.stage != "done"]:
            if stopped:
                publish("stopped")
                return
            ready = wait([w.link for w in active], timeout=1)
            for w in active:
                try:
                    if w.link in ready:
                        w.handle(pending, records)
                    elif time.monotonic() - w.last > 900:
                        raise TimeoutError("GPU heartbeat expired")
                except (EOFError, BrokenPipeError, ConnectionResetError, TimeoutError):
                    w.close()
                    print(
                        f"GPU {w.gpu} exited {w.proc.returncode}, unfinished {list(map(key, w.assigned.values()))}",
                        flush=True,
                    )
                    if w.restarts >= 3:
                        raise RuntimeError(
                            f"GPU {w.gpu} stopped repeatedly. See log/gpu-{w.gpu}.log"
                        )
                    pending.extendleft(reversed(list(w.assigned.values())))
                    workers[w.gpu] = Worker(w.gpu, lanes, w.restarts + 1, w.done)
            if time.monotonic() - last >= 2:
                publish("running")
        records.export()
        publish("completed")
        print("All committed", len(records.done), flush=True)
    except Exception as exc:
        publish("failed", str(exc))
        raise
    finally:
        for w in workers.values():
            w.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "command",
        choices=["start", "resume", "run", "service", "status", "stop", "check"],
    )
    p.add_argument("--lock", type=int)
    args = p.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "log").mkdir(exist_ok=True)
    status = ROOT / "progress.json"
    if args.command == "status":
        if not status.is_file():
            print("No evaluation progress yet")
            return
        x = read(status)
        print(
            x["state"],
            x["done"],
            "/",
            x["total"],
            "success",
            x["success"],
            "episodes/min",
            x["per_min"],
            "ETA (s)",
            x["eta_s"],
        )
        for name, s in x["suites"].items():
            print(name, s["success"], "/", s["done"], "of", s["total"])
        if x["error"]:
            print(x["error"])
        return
    if args.command == "check":
        signature, cases = prepare()
        saved = Records(signature, cases)
        print(
            "Verified",
            len(cases),
            "scenes and",
            len(saved.done),
            "saved episodes",
            signature,
        )
        return
    pidfile = ROOT / "controller.json"
    if args.command == "service":
        if args.lock is None:
            p.error("Missing lease")
        lock = os.fdopen(args.lock, "a")
    else:
        lock = (ROOT / ".lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if args.command != "stop":
                raise SystemExit("Evaluation already running. Use status.")
            pid = read(pidfile)["pid"]
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
            if b"sgr.full.run" not in cmdline or not {b"run", b"service"}.intersection(
                cmdline
            ):
                raise SystemExit("Controller PID no longer matches")
            os.kill(pid, signal.SIGTERM)
            print("Stopping evaluation", pid)
            return
        if args.command == "stop":
            print("No active evaluation")
            return
    with lock:
        gpus = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        lanes = int(os.environ.get("SGR_LANES", "4"))
        if not (
            1 <= lanes <= 8
            and len(set(gpus)) == len(gpus)
            and all(g.isdigit() for g in gpus)
        ):
            raise ValueError(
                "Expected distinct GPU ids and 1 to 8 environments per GPU"
            )
        if args.command in ("start", "resume"):
            with (ROOT / "log/controller.log").open("a") as out:
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "sgr.full.run",
                        "service",
                        "--lock",
                        str(lock.fileno()),
                    ],
                    pass_fds=(lock.fileno(),),
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            print(f"Started {proc.pid} · {ROOT} · http://127.0.0.1:7860/sgr#full")
            return
        write(
            pidfile, dict(pid=os.getpid(), gpus=gpus, lanes=lanes, started=time.time())
        )
        evaluate(gpus, lanes)


if __name__ == "__main__":
    main()
