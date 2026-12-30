"""Compare a proposed segment with task-matched and competing expert motions."""

import argparse
import json
from pathlib import Path

import numpy as np

ACQUISITION_GAP = 0.035


def coordinates(q):
    arms = np.asarray(q, dtype=np.float64).reshape(-1, 2, 7)
    scales = np.asarray([1, 1, 0.85, 0.4, 0.35, 0.23])
    angle = arms[:, :, :6]
    return np.concatenate(
        (np.cos(angle) * scales, np.sin(angle) * scales, arms[:, :, 6:] * 0.35), axis=2
    ).reshape(-1, 26)


class Support:
    def __init__(self, cache=Path("cache/rt50")):
        meta = json.loads((cache / "index.json").read_text())
        self.tasks = meta["tasks"]
        records = [e for e in meta["episodes"] if e["id"] % 20 != 19]
        self.rows = np.array([e["start"] for e in records])
        self.labels = np.array([self.tasks.index(e["task"]) for e in records])
        self.q = np.load(cache / "controls.npy", mmap_mode="r")
        self.pos = {}
        self.cut = np.flatnonzero(np.diff(self.labels)) + 1
        if not np.all(np.diff(self.labels) >= 0) or min(e["n"] for e in records) < 10:
            raise ValueError("Archive changed")

    def evidence(self, task, cmd, step=48):
        if (
            step not in (0, 24, 48)
            or cmd.shape != (24, 14)
            or not np.isfinite(cmd).all()
        ):
            raise ValueError("Expected a complete early proposal")
        if step not in self.pos:
            idx = self.rows[:, None] + step // 8 + np.arange(1, 4)
            self.pos[step] = coordinates(self.q[idx, :14]).reshape(len(idx), -1)
        diff = self.pos[step] - coordinates(cmd[7::8]).ravel()
        d = np.einsum("ij,ij->i", diff, diff)
        means = np.array([np.partition(v, 3)[:4].mean() for v in np.split(d, self.cut)])
        i = self.tasks.index(task)
        own = float(means[i])
        return {
            "distance": own,
            "gap": float(own - means.min()),
            "nearest": self.tasks[int(means.argmin())],
        }


def archives():
    for sub in ("feedback", "generalization"):
        base = Path("runs") / sub
        for path in sorted((base / "eval/release").glob("*/normal/*.json")):
            yield base, path
    for path in sorted(Path("runs/generation/eval/release").glob("*.json")):
        yield Path("runs/generation"), path


def prepare(root):
    expert = Support()
    data = []
    for base, path in archives():
        row = json.loads(path.read_text())
        if row["steps"] < 72:
            continue
        cmd = np.load(path.with_suffix(".npy"))
        task = row["task"]
        info = expert.evidence(task, cmd[48:72])
        layout = base / "scenes" / row["split"] / task / str(row["start"])
        if not (layout / "scene.json").is_file():
            raise ValueError(layout)
        data.append(
            {
                "scene": str(layout),
                "log": str(path),
                "task": task,
                "start": row["start"],
                "success": row["success"],
                **info,
            }
        )
    if len({(r["task"], r["start"]) for r in data}) != len(data):
        raise ValueError("Duplicate scenes")
    out = root / "sources.json"
    out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(
        "Development starts",
        len(data),
        "acquired",
        sum(r["gap"] >= ACQUISITION_GAP for r in data),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/branch"))
    prepare(p.parse_args().root)
