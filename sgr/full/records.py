"""Commit one trajectory at a time, then aggregate only those completed trajectories."""

import csv
import json
import math
import time

import numpy as np

from . import ROOT, SUITES, TOTAL, TRIALS, key


def check(case, row, actions, risks):
    n = row["steps"]
    if (
        row["case"] != key(case)
        or type(row["success"]) is not bool
        or type(n) is not int
        or not 0 < n <= case["limit"]
        or (not row["success"] and n != case["limit"])
        or actions.dtype != np.float32
        or actions.shape != (n, 14)
        or not np.isfinite(actions).all()
        or risks.shape != ((n + 7) // 8,)
        or not ((risks >= 0) & (risks <= 1)).all()
        or not math.isfinite(row["elapsed_s"])
    ):
        raise ValueError(f"Invalid trajectory {key(case)}")


class Records:
    def __init__(self, signature, cases):
        self.signature = signature
        self.cases = {key(c): c for c in cases}
        self.done = {}
        self.path = ROOT / "episodes"
        self.groups = {
            s: {t: [0, 0] for t in sorted({c["task"] for c in cases})} for s in SUITES
        }
        for file in sorted(self.path.glob("*/*/*.npz")):
            name = file.relative_to(self.path).with_suffix("").as_posix()
            with np.load(file, allow_pickle=False) as saved:
                row = json.loads(str(saved["metadata"]))
                if row["panel"] != signature:
                    raise ValueError(f"Wrong panel at {file}")
                check(self.cases[name], row, saved["actions"], saved["risks"])
            self.count(row)
        self.previous = len(self.done)
        self.first_result = None

    def count(self, row):
        name = row["case"]
        if name in self.done:
            raise ValueError(f"Repeated episode {name}")
        self.done[name] = row
        c = self.cases[name]
        group = self.groups[c["suite"]][c["task"]]
        group[0] += int(row["success"])
        group[1] += 1

    def commit(self, gpu, case, row, actions, risks):
        check(case, row, actions, risks)
        row = dict(row, panel=self.signature, gpu=gpu)
        target = self.path / (key(case) + ".npz")
        if target.exists():
            raise ValueError(f"Attempt to replace a completed episode {target}")
        target.parent.mkdir(exist_ok=True, parents=True)
        temp = target.with_suffix(".partial")
        with temp.open("wb") as f:
            np.savez(
                f,
                metadata=json.dumps(row, allow_nan=False),
                actions=actions,
                risks=risks,
            )
        temp.replace(target)
        self.count(row)
        if not self.first_result:
            self.first_result = time.time()

    def summary(self, state, workers, started, step, lanes, error=None):
        now = time.time()
        suites = {}
        for name, groups in self.groups.items():
            suites[name] = dict(
                done=sum(x[1] for x in groups.values()),
                success=sum(x[0] for x in groups.values()),
                total=len(groups) * TRIALS,
                tasks=groups,
            )
        n = len(self.done)
        if state == "completed" and (
            n != TOTAL
            or any(v[1] != TRIALS for g in self.groups.values() for v in g.values())
        ):
            raise ValueError("Incomplete panel")
        elapsed = now - (self.first_result or now)
        speed = (
            (n - self.previous - 1) / elapsed
            if n - self.previous >= 10 and elapsed > 0
            else 0
        )
        return dict(
            format="sgr-robotwin50-v1",
            panel=self.signature,
            state=state,
            started=started,
            updated=now,
            step=step,
            lanes=lanes,
            total=len(self.cases),
            done=n,
            success=sum(x["success"] for x in suites.values()),
            suites=suites,
            workers=workers,
            resumed=self.previous,
            error=error,
            per_min=round(60 * speed, 2),
            eta_s=round((len(self.cases) - n) / speed) if speed else None,
        )

    def export(self):
        target = ROOT / "episodes.csv"
        partial = target.with_suffix(".partial")
        with partial.open("w", newline="") as f:
            columns = [
                "suite",
                "task",
                "trial",
                "scene_seed",
                "initial_hash",
                "instruction",
                "limit",
                "success",
                "steps",
                "gpu",
                "elapsed_s",
                "time",
                "panel",
            ]
            writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for name in sorted(self.done):
                writer.writerow({**self.cases[name], **self.done[name]})
        partial.replace(target)
