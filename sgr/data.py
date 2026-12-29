"""Task-balanced sampling with distinct demonstrated, measured and recovered rows."""

import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from math import ceil

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import load_file

from .observations import ACTION_DIM, CAMERAS, HEIGHT, WIDTH


def load_index(root):
    meta = json.loads((root / "semantic.json").read_text())
    tokens = load_file(root / "instruction.safetensors")["tokens"]
    if len(tokens) != len(meta["sentences"]) or not torch.isfinite(tokens).all():
        raise ValueError("Invalid text cache")
    if meta["horizon"] != 24 or meta["stride"] != 1:
        raise ValueError("Expected 24-frame dense windows")
    return meta, tokens


def training_example(meta, task, number):
    (ep,) = [
        e
        for e in meta["episodes"]
        if e["id"] == f"episode_{number:07}"
        and e["task"] == task
        and e["split"] == "train"
        and e["source"] == "demo"
    ]
    return ep


def reset_rows(path, meta, sources, split):
    item = json.loads(path.read_text())
    seed = {"train": 0, "val": 1}[split]
    if (
        item["mode"] != "reset"
        or item["seed"] != seed
        or item["checkpoint"] is not None
    ):
        raise ValueError(f"Wrong source {path}")
    e = sources[item["task"], item["source_demo"]]
    if e["split"] != split or [m[1] for m in e["events"][:2]] != ["contact", "lift"]:
        raise ValueError(f"Invalid demonstration boundary {path}")
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as z:
        times, dz, q, a, rgb = [z[k] for k in ("times", "dz", "q", "action", "rgb")]
    verified = bool(
        dz[0].max() < 0.01
        and (dz[-3:].min(0) >= 0.03).any()
        and item["variant"].endswith("_retry")
    )
    if (
        verified != item["teacher"]
        or not np.array_equal(dz, item["dz"])
        or not np.array_equal(times, np.arange(0, 49, 4))
    ):
        raise ValueError(f"Unverified correction {path}")
    if (
        not np.isfinite(dz).all()
        or not np.isfinite(a).all()
        or not np.isfinite(q).all()
    ):
        raise ValueError(f"Invalid physical trace {path}")
    text = meta["sentences"].index(item["instruction"])
    if text != e["text"]:
        raise ValueError("Unmatched instruction")
    phase = 1 + (dz.max(1) >= 0.02).astype(int)
    t = times[:7]
    action = a[t[:, None] + np.arange(24)]
    # A successful normal lift is a verifier positive. Its artificial hold at
    # peak height is not a placement demonstration.
    info = np.column_stack(
        [
            np.full(len(t), text),
            phase[:7],
            phase[1:8],
            np.full(len(t), verified),
            np.ones(len(t)),
        ]
    )
    return item, rgb[:8], q[:7], action, info


def demo_rows(root, e):
    rows = np.load(root / e["file"], mmap_mode="r")
    if (
        len(rows) != e["size"]
        or not rows["teach"].all()
        or not np.array_equal(rows["start"], np.arange(len(rows)))
    ):
        raise ValueError(f"Non-dense demonstration {e['file']}")
    t = rows["start"]
    phase = np.searchsorted([x[0] for x in e["events"]], t, side="right")
    info = np.column_stack(
        (
            np.full(len(t), e["text"]),
            phase,
            phase[np.minimum(t + 4, len(t) - 1)],
            np.ones(len(t)),
            np.zeros(len(t)),
        )
    )
    return rows["rgb"], rows["q"], rows["action"], info


def resets(directory, meta, split):
    if meta.get("benchmark") == "robotwin2":
        from .robotwin.reset_data import resets as robotwin_resets

        yield from robotwin_resets(directory, meta, split)
        return
    sources = {(e["task"], e["id"]): e for e in meta["episodes"]}
    seed = {"train": 0, "val": 1}[split]
    jobs = sorted(directory.glob(f"*/s{seed}_*.json"))
    variants = defaultdict(set)
    for path in jobs:
        data = reset_rows(path, meta, sources, split)
        row = data[0]
        key = (row["task"], row["source_demo"])
        if row["variant"] in variants[key]:
            raise ValueError(f"Duplicate branch {path}")
        variants[key].add(row["variant"])
        yield data
    if not jobs or any(
        s != {"normal_continue", "miss_continue", "miss_retry", "open_retry"}
        for s in variants.values()
    ):
        raise ValueError(f"Missing paired reset branches in {directory} for {split}")


class Cache:
    """Encode disjoint ranges per rank once, replicate by in-place NCCL gather."""

    @torch.no_grad()
    def __init__(self, net, meta, tokens, args):
        from .gather import gather

        self.gather = gather
        self.lift_only = args.lift_only
        dev = net.mean.device
        self.tokens = tokens.to(dev)
        rank, world = dist.get_rank(), dist.get_world_size()
        groups = defaultdict(list)
        proxy_only = []
        known_only = getattr(args, "known_effects_only", False)
        measured, recovery = [], []
        rows, parts = [], []
        start = 0

        def add(rgb, q, action, info, delta):
            nonlocal start
            ids = np.arange(start, start + len(info))
            nxt = np.minimum(ids + delta, start + len(rgb) - 1)
            part = np.zeros((len(rgb), ACTION_DIM * 25 + 6), np.float32)
            part[: len(ids)] = np.column_stack(
                (q, action.reshape(len(ids), -1), info, nxt)
            )
            parts.append(part)
            rows.append((start, rgb))
            start += len(rgb)
            return ids

        for e in meta["episodes"]:
            if e["split"] == "train":
                if e["task"] not in meta["tasks"]:
                    raise ValueError("Training on held out task")
                ids = add(*demo_rows(args.base, e), 4)
                groups[e["task"]].extend(ids)
                if known_only and e.get("id", "").startswith("lerobot_"):
                    proxy_only.extend(ids)
        summary = Counter()
        if not args.no_reset:
            for item, rgb, q, action, info in resets(args.resets, meta, "train"):
                ids = add(rgb, q, action, info, 1)
                measured.extend(ids)
                summary["physical"] += 1
                if item["teacher"]:
                    recovery.extend(ids[:5])
                    summary["verified"] += 1
                    summary[item["task"]] += 1
            if not recovery:
                raise ValueError("No physical recovery targets")
        paired = []
        if getattr(args, "paired_contact", False):
            from .robotwin.reset_data import contacts

            if args.no_reset or meta.get("benchmark") != "robotwin2":
                raise ValueError("Paired contact requires RoboTwin resets")
            for task, normal, failed, retry in contacts(args.resets, meta):
                pos = add(*normal, 1)
                neg = add(*failed, 1)
                fix = add(*retry, 1)
                paired.append((pos[0], fix[0]))
                for subset in (pos, neg, fix):
                    measured.extend(subset)
                recovery.extend(fix[:5])
                summary["physical"] += 3
                summary["verified"] += 1
                summary[task] += 1
            if not paired:
                raise ValueError("No verified closed-gripper controls")
            summary["contact_pairs"] = len(paired)
        self.pairs = (
            torch.tensor(paired, dtype=torch.long, device=dev) if paired else None
        )
        self.summary = dict(
            summary,
            demonstrations={k: len(v) for k, v in groups.items()},
            recovery_windows=len(recovery),
        )
        self.groups = [torch.tensor(ids, device=dev) for ids in groups.values()]
        self.measured = torch.tensor(measured, dtype=torch.long, device=dev)
        self.recovery = torch.tensor(recovery, dtype=torch.long, device=dev)
        self.proxy_mask = None
        if known_only:
            if not proxy_only or meta.get("benchmark") != "robotwin2":
                raise ValueError(
                    "Expected RoboTwin LeRobot windows with only a closing label"
                )
            self.proxy_mask = torch.zeros(start, device=dev, dtype=torch.bool)
            self.proxy_mask[torch.tensor(proxy_only, device=dev)] = True
            self.summary["closing_only"] = len(proxy_only)
        data = np.concatenate(parts)
        if not np.isfinite(data).all():
            raise ValueError("Nonfinite transitions")
        self.info = torch.from_numpy(data).to(dev)
        block = ceil(start / world)
        left, right = rank * block, min(start, (rank + 1) * block)
        shape = (block * world, len(CAMERAS) * (HEIGHT // 16) * (WIDTH // 16), 256)
        if not rank:
            print("GPU patch bank", shape, self.summary, flush=True)
        self.features = torch.empty(shape, device=dev, dtype=torch.float32)
        net.vision.to(memory_format=torch.channels_last)

        def read(pair):
            pos, images = pair
            lo, hi = max(left, pos), min(right, pos + len(images))
            host = torch.empty(
                (hi - lo, *images.shape[1:]), dtype=torch.uint8, pin_memory=True
            )
            np.copyto(host.numpy(), images[lo - pos : hi - pos])
            return lo, host

        jobs = [(p, rgb) for p, rgb in rows if p < right and p + len(rgb) > left]
        with ThreadPoolExecutor(3) as pool:
            pending = []
            for i in range(len(jobs)):
                while len(pending) < 4 and i + len(pending) < len(jobs):
                    pending.append(pool.submit(read, jobs[i + len(pending)]))
                pos, images = pending.pop(0).result()
                for chunk in images.split(128):
                    end = pos + len(chunk)
                    self.features[pos:end].copy_(
                        net.visual_tokens(chunk.to(dev, non_blocking=True))
                    )
                    pos = end
                if i % 12 == 0:
                    torch.cuda.current_stream().synchronize()
        if world > 1:
            dist.all_gather_into_tensor(
                self.features, self.features[left : left + block]
            )
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    def sample(self, batch):
        dev = self.info.device

        def draw(bank, n):
            return bank.index_select(0, torch.randint(len(bank), (n,), device=dev))

        extra = batch // 12 if len(self.recovery) else 0
        n = batch - 2 * extra
        ids = [
            draw(bank, (n + i) // len(self.groups))
            for i, bank in enumerate(self.groups)
        ]
        pairs = getattr(self, "pairs", None)
        if pairs is not None:
            n_pair = extra // 2
            ids.append(draw(pairs, n_pair).flatten())
            extra -= n_pair
        if extra:
            ids.extend([draw(self.measured, extra), draw(self.recovery, extra)])
        ids = torch.cat(ids)
        row = self.info.index_select(0, ids)
        text, phase, after, teach, physical, future = row[:, -6:].unbind(1)
        u = torch.rand(batch, device=dev)
        query = (phase - (u < 0.35).float()).clamp_min(0)
        if self.proxy_mask is not None:
            # On LeRobot the only available event is closing. The next
            # object-level outcome is unknown, so do not query it as negative.
            query = query.masked_fill(self.proxy_mask.index_select(0, ids), 0.0)
        # A failed lift reached the contact region. Supervising only slot 1
        # leaves the earlier approach verifier blind to open-jaw arrivals.
        check_previous = (u < 0.42) & (phase == 1)
        if pairs is not None:
            # A policy reset at contact can still be on its first query,
            # whether the otherwise identical closing motion succeeded or failed.
            check_previous = u < 0.42
        measured_query = torch.ones_like(phase)
        if not self.lift_only:
            measured_query = measured_query - check_previous.float()
        query = torch.where(physical.bool(), measured_query, query)
        info = torch.stack(
            [
                text,
                query,
                (phase > query).float(),
                (after > query).float(),
                teach,
                physical,
            ],
            1,
        )
        return (
            self.gather(self.features, ids),
            self.gather(self.features, future.long()),
            row[:, :ACTION_DIM],
            row[:, ACTION_DIM:-6].view(batch, 24, ACTION_DIM),
            info,
        )
