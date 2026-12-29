"""Run native RoboTwin checks against immutable training checkpoints, independent of HTTP."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

PILOT = Path("runs/rt")
DEV = ("grab_roller", "lift_pot", "press_stapler")


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def plan(group, tasks, pilot=PILOT):
    if group in ("matched", "opened"):
        cases = sorted((pilot / "scenes/test/grab_roller").glob("*/expert.json"))
        if len(cases) != 3:
            raise ValueError("Expected three intervention controls")
        return [(p.parents[1].name, int(p.parent.name), p.parent) for p in cases]
    if group == "dev":
        return [(name, 870100, pilot / "scenes/test" / name / "870100") for name in DEV]
    if group == "confirm":
        cases = sorted((pilot / "confirm/test").glob("*/*/expert.json"))
        if len(cases) != 9:
            raise ValueError("Expected nine independent controls")
        return [(p.parents[1].name, int(p.parent.name), p.parent) for p in cases]
    if group != "final" or len(set(tasks)) != 50:
        raise ValueError("Expected fifty native tasks")
    return [(task, 980000, None) for task in sorted(tasks)]


def complete(out, task, seed, manifest):
    group = out.parent.name
    if group in ("matched", "opened"):
        control = out.parents[1] / ("normal_" + group) / out.name
        if not complete(control, task, seed, manifest):
            return False
    for path in out.glob(f"{task}-*.json"):
        row = read(path)
        if (
            row.get("requested_seed", row.get("seed")) == seed
            and row.get("task") == task
            and row.get("weights") == manifest["weights_sha256"]
            and row.get("step") == manifest["step"]
            and isinstance(row.get("success"), bool)
            and all(path.with_suffix(ext).is_file() for ext in (".mp4", ".npy"))
        ):
            return True
    return False


def launch(command, gpu, logfile):
    with logfile.open("ab") as f:
        proc = subprocess.Popen(
            command,
            stdout=f,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, GPU=gpu),
            start_new_session=True,
        )
        try:
            return proc.wait(timeout=1800)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            return -1


class Watch:
    def __init__(self, root, gpus):
        self.root = root
        self.gpus = gpus
        self.errors = []
        self.finished = set()
        self.state = {}

    def publish(self, state, **params):
        data = dict(state=state, time=time.time(), errors=self.errors, **params)
        tmp = self.root / "evaluation.partial"
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        tmp.replace(self.root / "evaluation.json")

    def check_fit(self, model, policy):
        folder = self.root / "fit"
        if (
            read(folder / (model.name + ".json")).get("weights")
            == policy["weights_sha256"]
        ):
            return
        logfile = self.root / "log" / f"fit-{model.name}.log"
        cmd = ["bash", "scripts/rt50.sh", "fit", "--model", str(model)]
        if launch(cmd, self.gpus[0], logfile):
            self.errors.append(logfile.name)

    def batch(self, group, epoch):
        if (group, epoch) in self.finished:
            return
        model = self.root / "checkpoints" / f"epoch-{epoch:04}"
        policy = read(model / "policy.json")
        if policy.get("epoch") != epoch or policy.get("format") != "sgr-rt50-v1":
            raise ValueError("Missing published checkpoint " + str(model))
        if group == "dev":
            self.check_fit(model, policy)
        out = self.root / "eval" / group / model.name
        out.mkdir(parents=True, exist_ok=True)
        jobs = plan(group, policy["tasks"])
        pending = [job for job in jobs if not complete(out, *job[:2], policy)]
        self.state = dict(group=group, epoch=epoch, expected=len(jobs))
        if pending:
            print("Evaluating", group, epoch, len(pending), flush=True)
            self.publish("running", **self.state)

            def process(slot):
                failures = []
                for task, seed, source in pending[slot :: len(self.gpus)]:
                    cmd = [
                        "bash",
                        "scripts/rt50_eval.sh",
                        "--model",
                        str(model),
                        "--out",
                        str(out),
                    ]
                    cmd += (
                        ["--source", str(source)]
                        if source
                        else ["--task", task, "--seed", str(seed)]
                    )
                    if group in ("matched", "opened"):
                        cmd += ["--intervention", group]
                    logfile = (
                        self.root / "log" / f"{group}-{epoch:04}-{task}-{seed}.log"
                    )
                    for attempt in range(2):
                        if complete(out, task, seed, policy):
                            break
                        code = launch(cmd, self.gpus[slot], logfile)
                        if complete(out, task, seed, policy):
                            break
                        print(
                            "Evaluation process failed",
                            logfile.name,
                            code,
                            attempt,
                            flush=True,
                        )
                    else:
                        failures.append(logfile.name)
                return failures

            with ThreadPoolExecutor(len(self.gpus)) as pool:
                for errors in pool.map(process, range(len(self.gpus))):
                    self.errors.extend(errors)
        self.finished.add((group, epoch))

    def poll(self):
        progress = read(self.root / "progress.json")
        history = self.root / "validation.jsonl"
        if history.exists():
            for row in history.read_text().splitlines(keepends=True):
                if row.endswith("\n"):
                    epoch = json.loads(row)["epoch"]
                    if epoch == 1 or epoch % 10 == 0:
                        self.batch("dev", epoch)
        if progress.get("state") == "completed":
            best = read(self.root / "best.json")
            if progress["best"] != best["path"]:
                raise ValueError("Changed final selection")
            # Evaluate both the last and the selected checkpoint on the same dev scenes.
            self.batch("dev", progress["epoch"])
            self.batch("dev", best["epoch"])
            for group in ("confirm", "matched", "opened", "final"):
                self.batch(group, best["epoch"])
            self.publish("error" if self.errors else "completed", **self.state)
            return True
        stale = (
            time.time() - read(self.root / "progress.json").get("time", time.time())
            > 300
        )
        self.publish("stale" if stale else "watching", **self.state)
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs/rt50"))
    p.add_argument("--gpus", default="3,5,7")
    args = p.parse_args()
    root = args.out.resolve()
    gpus = args.gpus.split(",")
    if not all(g.isdecimal() for g in gpus) or len(gpus) != len(set(gpus)):
        p.error("Provide distinct GPU indices")
    (root / "log").mkdir(parents=True, exist_ok=True)
    with (root / "eval.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (root / "watch.pid").write_text(str(os.getpid()) + "\n")
        watch = Watch(root, gpus)
        try:
            while not watch.poll():
                time.sleep(25)
        except Exception:
            watch.errors.append("watch.log")
            watch.publish("error", **watch.state)
            raise
        if watch.errors:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
