"""Rank-zero telemetry. A training sample is counted once per optimizer update."""

import json
import time

from . import RUN, write


class Status:
    def __init__(self, rank):
        self.rank = rank
        self.values = {}
        self.plan = None
        self.seconds = None

    def start(self, plan, step=0):
        self.plan = plan
        self.set(
            target=plan.total,
            step=step,
            phase="verify",
            state="running",
            next_eval=min((t for t in plan.eval if t > step), default=None),
            evaluating="校验模型、训练集与优化器",
        )

    def set(self, **items):
        if self.rank:
            return
        self.values.update(items, time=time.time())
        write(RUN / "live.json", self.values)

    def event(self, message):
        self.set(evaluating=message, state="evaluating")

    def log(self, stage, step, measure, elapsed, memory):
        if self.rank:
            return
        if self.values.get("phase") != stage.name or self.seconds is None:
            self.seconds = elapsed
        self.seconds = 0.15 * elapsed + 0.85 * self.seconds
        next_eval = min((t for t in self.plan.eval if t > step), default=None)
        # Forecast E2E time only after a complete joint update was observed.
        eta = (self.plan.total - step) * self.seconds if stage.name == "joint" else None
        self.set(
            phase=stage.name,
            phase_total=stage.steps,
            phase_step=step - stage.start,
            step=step,
            epoch=max(0, stage.epoch - 1),
            state="running",
            next_eval=next_eval,
            memory=memory,
            evaluating=None,
            seen=step * self.plan.batch,
            throughput=self.plan.batch / self.seconds,
            eta=eta,
            **measure,
        )
        self.append(
            "metrics", {k: v for k, v in self.values.items() if k != "validation"}
        )

    def append(self, key, row):
        if self.rank:
            return
        with (RUN / (key + ".jsonl")).open("a") as f:
            f.write(json.dumps(row, allow_nan=False, ensure_ascii=False) + "\n")

    def resume(self, step):
        if self.rank:
            return
        for name in ("metrics", "validation"):
            file = RUN / (name + ".jsonl")
            if not file.exists():
                continue
            valid = []
            for line in file.read_text().splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if row["step"] <= step:
                    valid.append(row)
            tmp = file.with_suffix(".partial")
            tmp.write_text(
                "".join(json.dumps(r, allow_nan=False) + "\n" for r in valid)
            )
            tmp.replace(file)
            if name == "metrics" and valid:
                self.values.update(valid[-1])
            if name == "validation" and valid:
                self.values["validation"] = valid[-1]["validation"]
        path = RUN / f"validation/step-{step:07}.json"
        if path.is_file():
            self.values["validation"] = json.loads(path.read_text())["validation"]
        self.set(
            step=step, state="running", evaluating="已校验并恢复训练断点", error=None
        )
