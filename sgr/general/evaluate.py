"""Measure held-out action errors and future event prediction independently."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .data import Windows
from .observations import ACTION_DIM
from .policy import Bundle, digest


def move(batch, device):
    return {
        key: batch[key].to(device, non_blocking=True)
        for key in ("rgb", "q", "text", "action", "y")
    }


def scores(labels, predictions):
    y, p = np.asarray(labels, dtype=int), np.asarray(predictions, dtype=float)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    if not len(y):
        return {"n": 0, "auc": None, "brier": None}
    from scipy.stats import rankdata

    ranks = rankdata(p)
    auc = (
        (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
        if n_pos and n_neg
        else None
    )
    return dict(
        n=len(y),
        positive=n_pos,
        auc=auc,
        brier=float(np.mean((p - y) ** 2)),
        base_rate=float(y.mean()),
        predicted=float(p.mean()),
    )


def select(dataset, limit):
    if limit == 0 or len(dataset) <= limit:
        return dataset
    pick = np.linspace(0, len(dataset) - 1, limit, dtype=int).tolist()
    return Subset(dataset, pick)


def _batches(net, root, split, semantic, batch_size, workers, limit):
    device = net.mean.device
    for stream in ("taught", "observed") if semantic else ("taught",):
        src = Windows(root, split, stream)
        if src.meta["horizon"] != net.cfg.horizon:
            raise ValueError("Horizon mismatch")
        loader = DataLoader(
            select(src, limit),
            batch_size,
            num_workers=workers,
            pin_memory=device.type == "cuda",
        )
        for batch in loader:
            x = move(batch, device)
            x["tokens"] = net.visual_tokens(x.pop("rgb"))
            yield stream, batch["task"], x


@torch.inference_mode()
def evaluate(
    net,
    root,
    split,
    *,
    semantic=True,
    batch_size=32,
    workers=0,
    limit=0,
    steps=6,
    frozen_batches=None,
):
    net.eval()
    device = net.mean.device
    rng = torch.Generator().manual_seed(71)
    action_errors, outcomes = defaultdict(list), defaultdict(list)
    batches = _batches(net, root, split, semantic, batch_size, workers, limit)
    # Only the trainer supplies a dedicated cache tied to a single validation
    # fold and frozen backbone. Full-split offline evaluation stays streaming.
    if frozen_batches is not None:
        if not frozen_batches:
            frozen_batches.extend(batches)
        batches = frozen_batches
    for stream, tasks, x in batches:
        context = net.encode_tokens(x["tokens"], x["q"], x["text"])
        if stream == "taught":
            noise = torch.randn(
                len(x["q"]), 1, net.cfg.horizon, ACTION_DIM, generator=rng
            )
            pred = net.propose(context, x["q"], noise.to(device), steps=steps)[:, 0]
            err = (pred - x["action"]).abs().mean(1).cpu().numpy()
            for task, value in zip(tasks, err, strict=True):
                action_errors[task].append(value)
        else:
            probability = (
                net.logits(context, x["q"], x["action"][:, None])
                .sigmoid()[:, 0]
                .tolist()
            )
            for task, y, p in zip(tasks, x["y"].tolist(), probability, strict=True):
                outcomes[task].append((y, p))
    result = {}
    for task in sorted(set(action_errors) | set(outcomes)):
        errors = action_errors[task]
        metrics = dict(n_imitation=len(errors))
        if errors:
            v = np.mean(errors, 0).reshape(2, -1)
            metrics.update(
                arm_mae_rad=float(v[:, :-1].mean()), gripper_mae=float(v[:, -1].mean())
            )
        if semantic:
            pairs = outcomes[task]
            metrics["progress"] = scores([a for a, _ in pairs], [p for _, p in pairs])
        result[task] = metrics
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--split", choices=["val", "test", "transfer"], default="val")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    bundle = Bundle(args.checkpoint, args.device)
    if bundle.info["data_hash"] != digest(args.data / "index.json"):
        raise ValueError("Use the indexed held-out split of the original training data")
    metrics = evaluate(
        bundle.net,
        args.data,
        args.split,
        semantic=bundle.info["mode"] == "joint",
        batch_size=args.batch,
        workers=args.workers,
        limit=args.limit,
    )
    if not metrics:
        raise ValueError("Empty evaluation split")
    body = (
        json.dumps(
            dict(split=args.split, sha256=bundle.info["weights_sha256"], tasks=metrics),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(body)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(body)


if __name__ == "__main__":
    main()
