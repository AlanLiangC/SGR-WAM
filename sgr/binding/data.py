"""Train exclusively on demonstrations. Group negatives by task and exact control tick."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from ..large.data import read_latents
from .model import BLOCKS, GROUP, PERIOD, project


def split(meta):
    """Whole trajectories, including both of their captions, stay together."""
    groups = defaultdict(list)
    val = defaultdict(list)
    words = defaultdict(list)
    for ep in meta["episodes"]:
        task = ep["task"]
        if ep["id"] % 20 == 19:
            val[task].append(ep["start"])
            continue
        words[task].extend(ep["text"])
        for tick in range(ep["n"] - BLOCKS):
            groups[task, tick].append(ep["start"] + tick)
    return groups, val, words


def schedule(groups, seed, batch):
    """Cover all groups with >=16 examples, reshuffling omitted remainders each pass."""
    rng = np.random.default_rng(seed)
    chunks = []
    for (_, tick), ids in groups.items():
        n = len(ids) // GROUP * GROUP
        if n:
            for _ in range(6 if tick == 0 else 1):
                chunks.append(rng.permutation(ids)[:n].reshape(-1, GROUP))
    ix = np.concatenate(chunks)
    rng.shuffle(ix)
    n = ix.size // batch * batch
    if not n or batch % GROUP:
        raise ValueError("Need complete contrast groups")
    return torch.from_numpy(ix.ravel()[:n].reshape(-1, batch))


def action_delta(q, after, scale):
    return ((after - q[:, None]) / scale).flatten(1)


class Bank:
    def __init__(
        self,
        device,
        base=Path("cache/rt50"),
        language=Path("cache/generalization/language.safetensors"),
    ):
        index = (base / "index.json").read_bytes()
        self.signature = hashlib.sha256(index).hexdigest()
        meta = json.loads(index)
        if meta["period"] != PERIOD or meta["horizon"] < PERIOD:
            raise ValueError("Invalid time axis")
        self.groups, val, words = split(meta)
        self.tasks = meta["tasks"]
        self.val = [torch.tensor(val[t], device=device) for t in self.tasks]
        with safe_open(language, framework="pt") as f:
            if f.metadata()["index"] != self.signature:
                raise ValueError("Changed text cache")
            table = f.get_tensor("language")
        # A single language vector per task. Never see even a caption of the query layout.
        text = torch.stack([table[words[t]].float().mean(0) for t in self.tasks])
        self.text = text.to(device)
        del table
        path = base / "controls.npy"
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != meta["control_sha256"]:
                raise ValueError("Changed controls")
        raw = np.load(path, mmap_mode="r")
        self.q = torch.from_numpy(raw[:, :14].copy()).to(device)
        # The archive stores q[t+1] == action[t]. Six successive observations
        # exactly match commands 7, 15, ..., 47 without a padded tail.
        if not np.array_equal(
            raw[
                [i for v in self.groups.values() for i in v], 14 + 7 * 14 : 14 + 8 * 14
            ],
            raw[[i + 1 for v in self.groups.values() for i in v], :14],
        ):
            raise ValueError("Misaligned controls")
        task = np.full(meta["n"], -1, dtype=np.int64)
        for e in meta["episodes"]:
            task[e["start"] : e["start"] + e["n"]] = self.tasks.index(e["task"])
        if np.any(task < 0):
            raise ValueError("Missing windows")
        self.task = torch.from_numpy(task).to(device)
        self.offset = torch.arange(1, BLOCKS + 1, device=device)
        train = torch.tensor(
            [i for v in self.groups.values() for i in v], device=device
        )
        q = self.q[train]
        self.mean = q.mean(0)
        self.std = q.std(0).clamp_min(0.05)
        self.scale = (
            (self.q[train + BLOCKS] - q).square().mean(0).sqrt().clamp_min(0.05)
        )
        self.info = {
            "train_windows": len(train),
            "train_episodes": sum(len(v) // 2 for v in words.values()),
            "validation_episodes": sum(map(len, self.val)),
            "index": self.signature,
        }
        self.z = read_latents(
            meta["episodes"], device, meta["n"], 0, decoded=True, project=project
        )
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    def metadata(self):
        return {
            key: getattr(self, key).cpu() for key in ("mean", "std", "scale", "text")
        }

    def batch(self, ids, dynamics):
        q = self.q[ids]
        u = action_delta(q, self.q[ids[:, None] + self.offset], self.scale)
        return (
            self.z.index_select(0, ids),
            self.text[self.task[ids]],
            (q - self.mean) / self.std,
            u,
            self.z.index_select(0, ids + BLOCKS) if dynamics else None,
        )
