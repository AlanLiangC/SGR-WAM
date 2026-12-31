"""Read and verify precomputed image embeddings for the spatial prior."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import math

import numpy as np
import torch
import torch.distributed as dist

from .prepare import latent_root, latent_file, SHAPE


from .vision import compact, unpack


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
