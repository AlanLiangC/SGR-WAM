"""Whole-episode sharding with deterministic coverage and witnessed recovery targets."""

import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from ..feedback.rolling_data import commands
from ..large.vision import unpack
from . import CACHE, CONTROL, INDEX, RECOVERY, TARGETS, digest, read, split
from .prepare import BASE, WORDS, groups
from .video import chunks, paths, verify

SHAPE = (48, 3, 24, 20)


def partition(meta, world):
    shards = [[] for _ in range(world)]
    sizes = [0] * world

    def count(chunk):
        return sum(ep["n"] for ep in chunk[1] if split(ep) == "train")

    for part in sorted(chunks(meta), key=count, reverse=True):
        rank = sizes.index(min(sizes))
        sizes[rank] += count(part)
        shards[rank].append(part)
    if min(sizes) == 0:
        raise ValueError("Each worker needs at least one shard")
    return shards, sizes


def order(n, count, seed):
    """Never drop a tail, even for the smallest shard."""
    g = torch.Generator().manual_seed(seed)
    seq = [torch.randperm(n, generator=g) for _ in range(math.ceil(count / n))]
    return torch.cat(seq)[:count]


def transfer(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def select(group, index):
    return {k: v.index_select(0, index) for k, v in group.items()}


def cat(*batches):
    return {k: torch.cat([d[k] for d in batches]) for k in batches[0]}


def windows(q, uv, episodes):
    """None of the history, action, goal or video targets can cross a reset."""
    fields = []
    offset = 0
    for ep in episodes:
        n = ep["n"]
        span = slice(ep["start"], ep["start"] + n)
        block = q[span]
        u, length = commands(block, ep["frames"])
        steps = np.arange(n)
        last = n - 1
        remaining = ep["frames"] - steps * 8
        future = np.minimum(steps[:, None] + np.arange(1, 5), last)
        previous = np.maximum(0, steps - 1)
        hand = np.minimum(steps[:, None] + np.array([3, 6]), last)
        fields.append(
            {
                "text_id": np.tile(ep["text"], (n, 1)),
                "q": block[:, :14],
                "u": u,
                "length": length,
                "remaining": remaining,
                "uv": uv[span][hand].reshape(n, 4, 2),
                "before": previous + offset,
                "future": future + offset,
                "past_q": block[previous, :14],
                "past_u": np.where(
                    (steps > 0)[:, None, None], u[previous, :8], block[:, None, :14]
                ),
                "has_past": steps > 0,
                "task_start": steps == 0,
                "train": np.full(n, split(ep) == "train"),
                "row": np.arange(ep["start"], ep["start"] + n),
            }
        )
        offset += n
    return {
        k: torch.from_numpy(np.concatenate([r[k] for r in fields])) for k in fields[0]
    }


def reset_batch(z, groups, ids, retry):
    b = len(ids)
    raw = select(groups, ids)
    n = raw["u"].size(1)
    q = raw["q"]
    u = q[:, None].expand(b, 32, 14).clone()
    u[:, :n] = raw["u"]
    view = z[raw["z"]]
    video = view[:, :, None].expand(b, 48, 3, 24, 20)
    goals = view[:, None].expand(b, 4, 48, 24, 20).clone()
    seen = torch.zeros((b, 4), dtype=torch.bool)
    has = torch.zeros(b, dtype=torch.bool)
    length = raw.get("length", torch.full((b,), n, dtype=torch.long))
    previous = raw
    if retry:
        # Each chain has three aligned 8-command segments. Use only verified
        # observations, including the endpoint if the rollout actually reached it.
        stage = raw["stage"]
        has = stage > 0
        previous = select(groups, ids - has.long())
        length = (3 - stage) * 8
        for j in range(3):
            target_ids = ids + torch.minimum(2 - stage, torch.full_like(stage, j))
            target = select(groups, target_ids)
            seen[:, j] = (stage + j < 3) & target["has_next"]
            goals[:, j] = z[target["target"]]
    return {
        "q": q,
        "u": u,
        "length": length,
        "remaining": torch.zeros_like(length),
        "uv": torch.zeros((b, 4, 2)),
        "past_q": previous["q"],
        "past_u": torch.where(has[:, None, None], previous["u"][:, :8], q[:, None]),
        "has_past": has,
        "past": z[previous["z"]],
        "video": video,
        "goals": goals,
        "seen": seen,
        "text_id": raw["text_id"],
        "kind": torch.full_like(length, 2 if retry else 1),
    }


class Data:
    def __init__(self, rank, world, seed, *, test_parts=None):
        base = read(BASE)
        self.rank, self.world, self.seed = rank, world, seed
        meta = read(INDEX)
        parts, sizes = partition(meta, world)
        local = parts[rank]
        if test_parts is None:
            seal = read(CACHE / "ready.json")
            if (
                seal["base"] != digest(BASE)
                or seal["n"] != meta["n"]
                or sum(sizes) != base["examples"]["train"]["windows"]
            ):
                raise ValueError("Training data have changed")
            for key in (INDEX, CONTROL, TARGETS, RECOVERY, WORDS):
                if (
                    Path(key).stat().st_mtime_ns
                    > (CACHE / "ready.json").stat().st_mtime_ns
                ):
                    raise ValueError(
                        f"Training inputs have changed after validation: {key}"
                    )
        else:
            # Test-only mode for inspecting completed shards while others encode.
            local = list(chunks(meta))[:test_parts]
        episodes = [e for _, eps in local for e in eps]
        with np.load(TARGETS) as labels:
            self.table = windows(
                np.load(CONTROL, mmap_mode="r"),
                labels["uv"].astype(np.float32),
                episodes,
            )
        self.train = self.table["train"].nonzero().flatten()
        self.val = (~self.table["train"]).nonzero().flatten()
        self.sizes = sizes if test_parts is None else [len(self.train)] * world
        if self.sizes[rank] != len(self.train) or not len(self.val):
            raise ValueError("Wrong local train/val counts")
        count = len(self.table["row"])
        self.video = torch.empty((count, *SHAPE), dtype=torch.bfloat16)
        offset = 0
        for i, eps in local:
            r = verify(i, eps, base["sources"][str(INDEX)], full=False)
            data = paths(i)[0]
            if test_parts is None and (
                r["sha"] != seal["videos"][i]
                or data.stat().st_mtime_ns > (CACHE / "ready.json").stat().st_mtime_ns
            ):
                raise ValueError(f"Video part {i} has changed")
            x = torch.from_numpy(np.load(data)).view(torch.bfloat16)
            if x.shape != (r["count"], *SHAPE):
                raise ValueError("Wrong latent shape")
            self.video[offset : offset + len(x)].copy_(x)
            offset += len(x)
        if offset != count:
            raise ValueError("Missing video windows")
        self.tokens = load_file(WORDS)
        source = load_file(RECOVERY)
        self.reset_z = unpack(source["latents"])
        self.resets = {}
        for subset in ("train", "val"):
            for name in ("keep", "retry", "pair", "choice"):
                key = f"{subset}/{name}"
                group = groups(source, subset, name)
                if name == "keep" and test_parts is None:
                    group["length"] = torch.tensor(seal["keep"][subset])
                group["text_id"] = base["texts"] + torch.tensor(
                    base["resets"][key + "_indices"]
                )
                self.resets[key] = group
        self.device_bank = None
        self._plans = {}

    def cache_video(self, device):
        # Warm and action-only phases have space for the whole rank's visual bank.
        self.device_bank = None if device is None else self.video.to(device)

    def text(self, batch):
        ids = batch.pop("text_id")
        batch["language"] = self.tokens["pooled"][ids]
        batch["text"] = (
            self.tokens["tokens"]
            .index_select(0, self.tokens["ids"][ids].long().flatten())
            .view(len(ids), 128, 4096)
        )
        return batch

    def demos(self, idx, caption, device):
        b = select(self.table, idx)
        b["text_id"] = b["text_id"].gather(1, caption[:, None])[:, 0]
        for key in ("train", "task_start", "row"):
            del b[key]
        previous, future = b.pop("before"), b.pop("future")
        b["seen"] = b["remaining"][:, None] > torch.arange(8, 33, 8)
        b["kind"] = torch.zeros_like(idx)
        video = self.video if self.device_bank is None else self.device_bank
        where = video.device
        b = transfer(self.text(b), device)
        b["video"] = video.index_select(0, idx.to(where)).to(device, non_blocking=True)
        first = video[:, :, 0]
        b["goals"] = (
            first.index_select(0, future.flatten().to(where))
            .unflatten(0, (len(idx), 4))
            .to(device, non_blocking=True)
        )
        b["past"] = first.index_select(0, previous.to(where)).to(
            device, non_blocking=True
        )
        return b

    def resets_batch(self, subset, name, ids, device):
        group = self.resets[subset + "/" + name]
        return transfer(
            self.text(reset_batch(self.reset_z, group, ids, name == "retry")), device
        )

    def pairs(self, subset, name, ids, device):
        group = select(self.resets[subset + "/" + name], ids)
        if name == "choice":
            group = self.text(group)
        for key in ("z", "target", "intact"):
            if key in group:
                group[key] = self.reset_z[group[key]]
        return transfer(group, device)

    def schedule(self, epoch, steps, ordinary, per_kind, pair_every=1):
        """Epochs use all local rows. Identical orders on resume, disjoint ranks."""
        key = (epoch, steps, ordinary, per_kind, pair_every)
        if key in self._plans:
            return self._plans[key]
        seed = self.seed + epoch * 1031
        n = steps * ordinary
        ids = self.train[order(len(self.train), n, seed + 11 * self.rank)]
        captions = torch.randint(
            2, (n,), generator=torch.Generator().manual_seed(seed + 11 * self.rank + 1)
        )

        def sampled(name, size, k, stride=1):
            n = len(self.resets["train/" + name]["q"])
            draws = math.ceil(steps / stride)
            return order(n, draws * self.world * size, seed + k).view(
                draws, self.world, size
            )[:, self.rank]

        plan = {
            "demo": ids.view(steps, ordinary),
            "caption": captions.view(steps, ordinary),
            "retry": sampled("retry", per_kind, 201),
            "keep": sampled("keep", per_kind, 202),
            "pair": sampled("pair", 8, 203, pair_every),
            "choice": sampled("choice", 2, 204, pair_every),
        }
        self._plans = {key: plan}
        return plan

    def train_batch(self, epoch, step, steps, ordinary, per_kind, device, pair_every=1):
        plan = self.schedule(epoch, steps, ordinary, per_kind, pair_every)
        a = {k: plan[k][step] for k in ("demo", "caption", "retry", "keep")}
        batch = cat(
            self.demos(a["demo"], a["caption"], device),
            self.resets_batch("train", "retry", a["retry"], device),
            self.resets_batch("train", "keep", a["keep"], device),
        )
        aux = (
            None
            if step % pair_every
            else {
                name: self.pairs("train", name, plan[name][step // pair_every], device)
                for name in ("pair", "choice")
            }
        )
        return batch, aux
