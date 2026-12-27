"""One distributed pass over training images, followed by on-device sampling."""

from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby, islice
from math import ceil
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist

from .attention import standardize
from .data import mapped
from .gpu import layout
from .observations import ACTION_DIM, CAMERAS, HEIGHT, WIDTH


def torch_gather(features, ids):
    return features.index_select(0, ids).bfloat16()


def partition(stream, shard, count, spans=1):
    """Split each task's uniform distribution into equal probability intervals.

    A boundary row can belong to two shards, each with its own fraction of the
    row's mass. Even a task with a single labelled window works on all ranks.
    """
    tasks = defaultdict(list)
    for task, ref in zip(stream.tasks, stream.refs, strict=True):
        tasks[task].append(ref)
    refs, intervals = [], []
    for task in sorted(tasks):
        rows = tasks[task]
        n = len(rows)
        start, fraction = divmod(shard * n, count)
        end = ceil((shard + spans) * n / count)
        intervals.append(
            (len(refs), fraction / count, spans * n / count, end - start - 1)
        )
        refs.extend(rows[start:end])
        if end > n:
            refs.extend(rows[: end - n])
    return refs, intervals


class Sampler:
    def __init__(self, split, lookup, device):
        refs, intervals = split
        self.lookup = torch.tensor([lookup[r] for r in refs], device=device)
        self.intervals = torch.tensor(intervals, dtype=torch.float32, device=device)

    def draw(self, batch):
        device = self.lookup.device
        t = torch.randint(len(self.intervals), (batch,), device=device)
        offset, start, length, last = self.intervals.index_select(0, t).unbind(1)
        pos = (start + torch.rand(batch, device=device) * length).floor().minimum(last)
        return self.lookup.index_select(0, (offset + pos).long())


class MixedTargets:
    """Reserve part of the same imitation batch for verified simulated corrections."""

    def __init__(self, demos, corrections, rate):
        self.demos, self.corrections, self.rate = demos, corrections, rate

    def draw(self, batch):
        n = round(batch * self.rate)
        if not 0 < n < batch:
            raise ValueError("Batch too small for the requested correction fraction")
        return torch.cat([self.demos.draw(batch - n), self.corrections.draw(n)])


def corrections(data):
    refs, tasks = [], []
    for ref, task in zip(data.refs, data.tasks, strict=True):
        i, j = ref
        ep = data.meta["episodes"][i]
        if ep["source"] == "rollout" and j in ep["observed"]:
            # validate() already rejects y=0 for an imitation row.
            refs.append(ref)
            tasks.append(task)
    if not refs:
        raise ValueError(
            "No verified rollout targets. Set --correction-share 0 or collect successful retries."
        )
    return SimpleNamespace(refs=refs, tasks=tasks)


def _read(root, episodes, refs, horizon, *, pin=True):
    """Read an ordered range into a pinned staging buffer, never the full corpus."""
    n = len(refs)
    images = torch.empty(
        (n, len(CAMERAS), HEIGHT, WIDTH, 3), dtype=torch.uint8, pin_memory=pin
    )
    info = torch.empty(
        (n, (horizon + 1) * ACTION_DIM + 2), dtype=torch.float32, pin_memory=pin
    )
    rgb, data = images.numpy(), info.numpy()
    pos = 0
    for i, group in groupby(refs, key=lambda ref: ref[0]):
        ep = episodes[i]
        if ep["split"] != "train":
            raise ValueError("Non-training sample in feature cache")
        rows = mapped(root / ep["file"])
        indices = [j for _, j in group]
        end = pos + len(indices)
        if indices[-1] - indices[0] == len(indices) - 1:
            x = rows[indices[0] : indices[-1] + 1]
        else:
            x = rows[indices]
        if not np.isin(x["y"], [-1, 0, 1]).all() or ((x["y"] == 0) & x["teach"]).any():
            raise ValueError(f"Invalid outcomes in {ep['file']}")
        rgb[pos:end] = x["rgb"]
        data[pos:end, :ACTION_DIM] = x["q"]
        data[pos:end, ACTION_DIM:-2] = x["action"].reshape(len(x), -1)
        data[pos:end, -2] = ep["text"]
        data[pos:end, -1] = x["y"]
        pos = end
    return images, info


def _prefetch(data, refs, batch, workers):
    chunks = (refs[i : i + batch] for i in range(0, len(refs), batch))

    def read(block):
        return _read(data.root, data.meta["episodes"], block, data.meta["horizon"])

    if workers == 0:
        yield from map(read, chunks)
        return
    with ThreadPoolExecutor(workers) as pool:
        pending = deque(pool.submit(read, part) for part in islice(chunks, workers + 1))
        while pending:
            yield pending.popleft().result()
            more = next(chunks, None)
            if more:
                pending.append(pool.submit(read, more))


def _replica_group(replicas):
    if replicas == dist.get_world_size():
        return dist.group.WORLD
    for first in range(0, dist.get_world_size(), replicas):
        ranks = list(range(first, first + replicas))
        group = dist.new_group(ranks)
        if dist.get_rank() in ranks:
            own = group
    return own


class Cache:
    @torch.no_grad()
    def __init__(self, net, demo, observed, monitor, args):
        rank, world = dist.get_rank(), dist.get_world_size()
        device = net.mean.device
        streams = [demo, observed] if observed is not None else [demo]
        n = len(demo) if observed is None else len(set(demo.refs).union(observed.refs))
        shape = (net.position.shape[1], net.patch[1].in_features)
        self.plan = layout(
            n, shape, world, *monitor.capacity(), args.min_vram, args.cache_dtype
        )
        replicas = self.plan.replicas
        shard, replica = divmod(rank, replicas)
        splits = [
            partition(d, shard, self.plan.partitions, self.plan.spans) for d in streams
        ]
        share = getattr(args, "correction_share", 0)
        if share:
            splits.append(
                partition(
                    corrections(demo), shard, self.plan.partitions, self.plan.spans
                )
            )
        refs = sorted(set().union(*(s[0] for s in splits)))
        lookup = {ref: i for i, ref in enumerate(refs)}
        self.samplers = [Sampler(s, lookup, device) for s in splits]
        if share:
            self.samplers[0] = MixedTargets(
                self.samplers[0], self.samplers.pop(), share
            )
        self.vectors = demo.vectors.to(device)
        self.gather = torch_gather
        if not args.torch_gather:
            from .gather import gather

            self.gather = gather
        self.horizon = net.cfg.horizon
        block = ceil(len(refs) / replicas)
        self.windows = len(refs)
        start = replica * block
        self.features = torch.empty(
            (block * replicas, *shape), dtype=self.plan.dtype, device=device
        )
        self.info = torch.empty(
            (block * replicas, (self.horizon + 1) * ACTION_DIM + 2), device=device
        )
        if not rank:
            print(
                f"Cache {n:,} training windows, {self.plan}, local shape {self.features.shape}",
                flush=True,
            )
        net.vision.to(memory_format=torch.channels_last)
        pos = start
        pending = deque()
        for rgb, info in _prefetch(
            demo, refs[start : start + block], args.encode_batch, args.workers
        ):
            end = pos + len(info)
            self.info[pos:end].copy_(info, non_blocking=True)
            x = rgb.to(device, non_blocking=True)
            # Limit in-flight pinned buffers even when preprocessing a large corpus.
            pending.append(torch.cuda.current_stream().record_event())
            if len(pending) > 3:
                pending.popleft().synchronize()
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=self.plan.dtype == torch.bfloat16
            ):
                self.features[pos:end].copy_(standardize(net, net.visual_tokens(x)))
            pos = end
        if replicas > 1:
            group = _replica_group(replicas)
            for tensor in (self.features, self.info):
                # In-place NCCL AllGather. Each worker only encoded its own range.
                dist.all_gather_into_tensor(
                    tensor, tensor[start : start + block], group=group
                )
        if observed is not None:
            y = self.info[:, -1].index_select(0, self.samplers[1].lookup)
            if not ((y == 0) | (y == 1)).all():
                raise ValueError("Unobserved outcome in labelled stream")
        if not self.info[: len(refs)].isfinite().all():
            raise ValueError("Nonfinite command or observation")
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    def get(self, ids):
        info = self.info.index_select(0, ids)
        return (
            self.gather(self.features, ids),
            info[:, :ACTION_DIM],
            self.vectors.index_select(0, info[:, -2].long()),
            info[:, ACTION_DIM:-2].view(-1, self.horizon, ACTION_DIM),
            info[:, -1],
        )
