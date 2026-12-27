"""Shared transition format. Only observation, instruction and the actual commands enter W."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch.utils.data import Dataset

from .observations import ACTION_DIM, CAMERAS, HEIGHT, WIDTH

VERSION = 1
SPLITS = ("train", "val", "test")
UNKNOWN = -1


def split_for(task, *, demo=None, seed=None, heldout=()):
    if (demo is None) == (seed is None):
        raise ValueError("Specify one demonstration id or simulation seed")
    if task in heldout:
        return "transfer"
    if demo is not None:
        return {8: "val", 9: "test"}.get(demo % 10, "train")
    if seed not in range(len(SPLITS)):
        raise ValueError("Expected a RoboDojo seed in 0, 1, 2")
    return SPLITS[seed]


def records(size, horizon):
    dtype = np.dtype(
        [
            ("start", "<i4"),
            ("q", "<f4", (ACTION_DIM,)),
            ("action", "<f4", (horizon, ACTION_DIM)),
            ("y", "i1"),
            ("teach", "?"),
            ("rgb", "u1", (len(CAMERAS), HEIGHT, WIDTH, 3)),
        ],
        align=True,
    )
    return np.zeros(size, dtype=dtype)


def validate(rows):
    if not len(rows) or not np.isin(rows["y"], [UNKNOWN, 0, 1]).all():
        raise ValueError("Expected nonempty data and outcomes in {-1,0,1}")
    if (rows["teach"] & (rows["y"] == 0)).any():
        raise ValueError("A failed outcome cannot be a demonstration target")
    if not np.isfinite(rows["q"]).all() or not np.isfinite(rows["action"]).all():
        raise ValueError("Non-finite joint command")
    if rows["start"][0] < 0 or np.any(np.diff(rows["start"]) <= 0):
        raise ValueError(
            "Transition starts must be increasing, distinct and nonnegative"
        )


def describe(rows):
    validate(rows)
    return dict(
        size=len(rows),
        records_sha256=hashlib.sha256(memoryview(rows).cast("B")).hexdigest(),
        taught=np.flatnonzero(rows["teach"]).tolist(),
        observed=np.flatnonzero(rows["y"] >= 0).tolist(),
        positive=int(np.sum(rows["y"] == 1)),
    )


def statistics(directory, episodes):
    # Only verified demonstration targets in the training fold define the action units.
    states, deltas, low, high = [], [], [], []
    for ep in episodes:
        if ep["split"] != "train" or not ep["taught"]:
            continue
        rows = np.load(directory / ep["file"], mmap_mode="r", allow_pickle=False)
        select = ep["taught"]
        q, a = rows["q"][select], rows["action"][select]
        states.append(q)
        deltas.append((a - q[:, None]).reshape(-1, ACTION_DIM))
        low.append(a.min((0, 1)))
        high.append(a.max((0, 1)))
    if not states:
        raise ValueError(
            "No train demonstrations. Check --tasks, --limit and --holdout"
        )
    q = np.concatenate(states).astype(np.float64)
    diff = np.concatenate(deltas).astype(np.float64)
    return dict(
        q_mean=q.mean(0).tolist(),
        q_std=q.std(0).clip(0.05).tolist(),
        scale=np.sqrt(np.mean(diff**2, 0)).clip(0.03).tolist(),
        low=np.min(low, 0).tolist(),
        high=np.max(high, 0).tolist(),
    )


def index(path):
    table = json.loads((Path(path) / "index.json").read_text())
    if table["version"] != VERSION or table["action_dim"] != ACTION_DIM:
        raise ValueError("Incompatible data. Re-run preparation")
    return table


@lru_cache(maxsize=48)
def mapped(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


class Windows(Dataset):
    """Separate example streams avoid diluting sparse outcomes with unlabelled demos."""

    def __init__(self, root, split, stream):
        if stream not in ("taught", "observed"):
            raise ValueError(stream)
        self.root, self.split, self.stream = Path(root), split, stream
        self.meta = index(root)
        self.vectors = load_file(self.root / "instructions.safetensors")["vectors"]
        self.refs, self.tasks = [], []
        self.positives = 0
        for i, ep in enumerate(self.meta["episodes"]):
            if ep["split"] != split:
                continue
            self.refs.extend((i, j) for j in ep[stream])
            self.tasks.extend([ep["task"]] * len(ep[stream]))
            if stream == "observed":
                self.positives += ep["positive"]

    def __len__(self):
        return len(self.refs)

    def __getitem__(self, index):
        i, j = self.refs[index]
        ep = self.meta["episodes"][i]
        row = mapped(self.root / ep["file"])[j]
        return dict(
            rgb=torch.from_numpy(row["rgb"].copy()),
            q=torch.from_numpy(row["q"].copy()),
            action=torch.from_numpy(row["action"].copy()),
            text=self.vectors[ep["text"]],
            y=float(row["y"]),
            task=ep["task"],
            episode=ep["id"],
            start=int(row["start"]),
        )
