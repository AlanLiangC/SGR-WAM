"""Distributed loading, compact resident features and complete, shuffled coverage per epoch."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math

import numpy as np
import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import load_file

from .prepare import latent_root, latent_file, SHAPE
from .text import signature
from .vision import compact, unpack


def schedule(n, world, demos, seed, epoch):
    # Repeat the few leading examples needed to fill the final batch. No dropped tail.
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed + epoch))
    total = math.ceil(n / (world * demos)) * world * demos
    return order.repeat(math.ceil(total / n))[:total].view(-1, world, demos)


def read_latents(eps, device, n, extra, *, decoded=False, project=None):
    rank, world = (
        (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    )
    cache = latent_root()
    shard = math.ceil(n / world)
    lo, hi = shard * rank, min(n, shard * (rank + 1))
    host = np.zeros((shard, *SHAPE), np.uint16)

    def load(ep):
        start, end = ep["start"], ep["start"] + ep["n"]
        buf = latent_file(cache, ep["id"]).read_bytes()
        if hashlib.sha256(buf).hexdigest() != ep["sha256"]:
            raise ValueError(f"Corrupt image cache at episode {ep['id']}")
        a, b = max(start, lo), min(end, hi)
        host[a - lo : b - lo] = np.frombuffer(buf, dtype=np.uint16).reshape(-1, *SHAPE)[
            a - start : b - start
        ]

    with ThreadPoolExecutor(8) as pool:
        list(
            pool.map(
                load, [e for e in eps if e["start"] < hi and e["start"] + e["n"] > lo]
            )
        )
    if project is not None and not decoded:
        raise ValueError("Project decoded features only")
    shape = (
        SHAPE
        if project is None
        else project(
            torch.zeros((1, *SHAPE), dtype=torch.bfloat16, device=device)
        ).shape[1:]
    )
    bank = torch.empty(
        (n + extra, *shape),
        device=device,
        dtype=torch.bfloat16 if decoded else torch.uint8,
    )
    host = torch.from_numpy(host).view(torch.bfloat16)
    for start in range(0, shard, 4096):
        block = host[start : start + 4096].to(device)
        torch._assert_async(torch.isfinite(block).all(), "Invalid Wan latent")
        packed = compact(block)
        if world == 1:
            gathered = packed
        else:
            gathered = packed.new_empty((world * len(block), *SHAPE))
            dist.all_gather_into_tensor(gathered, packed)
        for i, part in enumerate(gathered.chunk(world)):
            dest = bank[i * shard + start : min(n, i * shard + start + len(part))]
            values = unpack(part[: len(dest)]) if decoded else part[: len(dest)]
            dest.copy_(project(values) if project is not None else values)
            del values
        del block, packed, gathered
    return bank


class Bank:
    def __init__(self, base, device):
        meta = json.loads((base / "index.json").read_text())
        self.meta = meta
        n = self.n = meta["n"]
        aux = load_file(base / "native.safetensors")
        extra = len(aux["rows"])
        self.latents = read_latents(meta["episodes"], device, n, extra)
        self.latents[n:] = compact(aux["latents"].to(device))
        sentences = meta["sentences"]
        self.tokens = torch.empty(
            (len(sentences) + len(aux["tokens"]), 64, 1024),
            dtype=torch.bfloat16,
            device=device,
        )
        count = 0
        for path in sorted(base.glob("text-*.safetensors")):
            with safe_open(path, framework="pt") as f:
                x = f.get_tensor("tokens")
                if int(f.metadata()["start"]) != count or f.metadata()[
                    "digest"
                ] != signature(sentences[count : count + len(x)]):
                    raise ValueError("Text table mismatch")
                self.tokens[count : count + len(x)].copy_(x)
                count += len(x)
        if count != len(sentences):
            raise ValueError("Incomplete text encoding")
        self.tokens[count:].copy_(aux["tokens"])
        with (base / "controls.npy").open("rb") as stream:
            if (
                hashlib.file_digest(stream, "sha256").hexdigest()
                != meta["control_sha256"]
            ):
                raise ValueError("Changed control table")
        raw = np.load(base / "controls.npy", mmap_mode="r")
        matrix = np.empty((n + extra, 357), np.float32)
        matrix[:n, :352] = raw
        matrix[:n, 352] = np.arange(n) + 1
        matrix[:n, 354:] = [0, 1, 1]
        second = np.zeros(n + extra, np.int64)
        for ep in meta["episodes"]:
            a = ep["start"]
            b = a + ep["n"]
            matrix[a:b, 353] = ep["text"][0]
            second[a:b] = ep["text"][1]
            matrix[b - 1, 352] = b - 1
            matrix[b - 1, 356] = 0
        matrix[n:] = aux["rows"].numpy()
        matrix[n:, 352] += n
        matrix[n:, 353] += count
        second[n:] = matrix[n:, 353]
        self.rows = torch.from_numpy(matrix).to(device)
        self.alt = torch.from_numpy(second).to(device)
        for name in ("physical", "retry", "pairs"):
            ids = aux[name] + n
            if not (matrix[ids, 354] == 1).all():
                raise ValueError("Validation leakage into reset sampling")
            setattr(self, name, ids.to(device))
        self.val = torch.from_numpy(np.flatnonzero(matrix[:, 354] >= 2)).to(device)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    def batch(self, ids):
        def draw(src):
            return src.index_select(0, torch.randint(len(src), (2,), device=ids.device))

        idx = torch.cat(
            [ids, draw(self.pairs).flatten(), draw(self.physical), draw(self.retry)]
        )
        row = self.rows.index_select(0, idx)
        valid, phase, nxt, text, kind, teach, ready = row[:, 350:].unbind(1)
        text = torch.where(
            torch.rand_like(text) < 0.5, text.long(), self.alt.index_select(0, idx)
        )
        # Never train a missing object outcome as a negative. The action path
        # still sees the post-close query encountered in live control.
        u = torch.rand_like(phase)
        measured = kind > 0
        query = torch.where(
            measured, (u > 0.42).float(), ((phase > 0) & (u > 0.5)).float()
        )
        after = self.rows[:, 351].index_select(0, nxt.long())
        known = measured | (query == 0)
        info = torch.stack(
            [
                query,
                (phase > query).float(),
                (after > query).float(),
                teach,
                kind,
                valid,
                ready,
                known.float(),
            ],
            1,
        )
        return (
            unpack(self.latents.index_select(0, idx)),
            unpack(self.latents.index_select(0, nxt.long())),
            self.tokens.index_select(0, text),
            row[:, :14],
            row[:, 14:350].reshape(-1, 24, 14),
            info,
        )
