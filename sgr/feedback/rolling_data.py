"""Read complete release trajectories with two cached phrasings and no cross-episode tails."""

import hashlib
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from ..large.prepare import SHAPE, latent_file, latent_root
from .stair import LENGTH, PERIOD


def partition(episodes, world):
    shards = [[] for _ in range(world)]
    sizes = [0] * world
    for ep in sorted(episodes, key=lambda ep: -ep["n"]):
        rank = sizes.index(min(sizes))
        shards[rank].append(ep)
        sizes[rank] += ep["n"]
    if not min(sizes):
        raise ValueError("Empty shard")
    return shards, sizes


def commands(rows, frames):
    """Append the aligned final block from the next cached 24-command window."""
    if len(rows) != math.ceil(frames / PERIOD):
        raise ValueError("Inconsistent length")
    a = rows[:, 14:350].reshape(-1, 24, 14)
    lengths = np.minimum(LENGTH, frames - PERIOD * np.arange(len(rows)))
    if not np.array_equal(a[1:, :16], a[:-1, 8:]):
        raise ValueError("Control overlap is corrupt")
    if not np.array_equal(rows[:, 350], np.minimum(24, lengths)):
        raise ValueError("Control padding is corrupt")
    tail = a[np.minimum(np.arange(len(rows)) + 1, len(rows) - 1), 16:]
    return np.concatenate([a, tail], axis=1), lengths


def load_text(words, device, pool, *, dense=False):
    """Cache complete BF16 contexts or keep only the non-padding span on larger shards."""
    from nomoswam.config import PROMPT
    from nomoswam.data.samples import context

    def lookup(text):
        raw = context("robotwin", PROMPT.format(task=text)).to(torch.bfloat16)
        if not torch.isfinite(raw).all() or raw.shape != (128, 4096):
            raise ValueError("Corrupt release context")
        if dense:
            return raw
        end = int(raw.ne(0).any(1).nonzero()[-1, 0]) + 1
        return raw[:end].clone()

    vectors = list(pool.map(lookup, words))
    if dense:
        return torch.stack(vectors).to(device), None
    offsets = [torch.zeros(4096, dtype=torch.bfloat16)[None], *vectors]
    ix = np.zeros((len(words), 128), np.int64)
    start = 1
    for i, v in enumerate(vectors):
        ix[i, : len(v)] = start + np.arange(len(v))
        start += len(v)
    return torch.cat(offsets).to(device), torch.from_numpy(ix).to(device)


class Bank:
    def __init__(
        self, cache, index, episodes, codec, device, *, packed=False, dense_text=False
    ):
        from ..large.vision import compact

        latents = latent_root()
        words = {}
        n = sum(e["n"] for e in episodes)
        self.n, self.device, self.packed = n, device, packed
        path = cache / "controls.npy"
        rows = np.load(path, mmap_mode="r")
        x = np.empty((n, *SHAPE), np.uint16)
        joint = np.empty((n, 14), np.float32)
        u = np.empty((n, LENGTH, 14), np.float32)
        text = np.empty((n, 2), np.int64)
        valid = np.empty(n, np.int64)

        def image(ep, pos, bank):
            b = latent_file(latents, ep["id"]).read_bytes()
            if hashlib.sha256(b).hexdigest() != ep["sha256"]:
                raise ValueError(f"Changed frame bank {ep['id']}")
            bank[pos : pos + ep["n"]] = np.frombuffer(b, np.uint16).reshape(
                ep["n"], *SHAPE
            )

        position = 0
        work = []
        with ThreadPoolExecutor(8) as pool:
            for ep in episodes:
                nxt = position + ep["n"]
                work.append(pool.submit(image, ep, position, x))
                sl = slice(position, nxt)
                window = rows[ep["start"] : ep["start"] + ep["n"]]
                joint[sl] = window[:, :14]
                u[sl], valid[sl] = commands(window, ep["frames"])
                text[sl] = [words.setdefault(key, len(words)) for key in ep["text"]]
                position = nxt
            for f in work:
                f.result()
            self.z = torch.empty(
                (n, *SHAPE),
                device=device,
                dtype=torch.uint8 if packed else torch.bfloat16,
            )
            for i in range(0, n, 4096):
                t = torch.from_numpy(x[i : i + 4096]).view(torch.bfloat16).to(device)
                torch._assert_async(torch.isfinite(t).all(), "Non-finite visual bank")
                self.z[i : i + 4096].copy_(compact(t) if packed else t)
            del x
            self.vectors, self.mapping = load_text(
                [index["sentences"][i] for i in words], device, pool, dense=dense_text
            )
        self.q = torch.from_numpy(joint).to(device)
        self.state = torch.from_numpy(codec.normalize(joint)).to(device, torch.bfloat16)
        self.u = torch.from_numpy(codec.normalize(u, "action")).to(device)
        self.text = torch.from_numpy(text).to(device)
        self.valid = torch.from_numpy(valid).to(device)
        self.ids = torch.arange(LENGTH, device=device)
        self.offsets = self.ids[PERIOD - 1 :: PERIOD] + 1

    def order(self, size, seed):
        if size < self.n:
            raise ValueError("An epoch must cover the full shard")
        order = torch.randperm(self.n, generator=torch.Generator().manual_seed(seed))
        return order.repeat(math.ceil(size / self.n))[:size].to(self.device)

    def batch(self, idx):
        from ..large.vision import unpack

        valid = self.valid[idx]
        has_next = valid[:, None] > self.offsets[None]
        z = self.z[idx]
        future = self.z[idx[:, None] + (self.offsets // PERIOD) * has_next.long()]
        if self.packed:
            z, future = unpack(z), unpack(future)
        words = torch.randint(2, idx.shape, device=idx.device)
        word_ids = self.text[idx, words]
        context = (
            self.vectors.index_select(0, word_ids)
            if self.mapping is None
            else self.vectors[self.mapping[word_ids]]
        )
        return {
            "z": z,
            "state": self.state[idx],
            "q": self.q[idx],
            "u": self.u[idx],
            "text": context,
            "future": future,
            "valid": self.ids[None] < valid[:, None],
            "has_next": has_next,
        }
