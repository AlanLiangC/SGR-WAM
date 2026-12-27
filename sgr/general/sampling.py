"""Validate stochastic proposal scale on the demonstration validation fold only."""

import argparse
from collections import defaultdict
from pathlib import Path
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from .policy import Bundle, digest
from .data import Windows
from .observations import ACTION_DIM


@torch.inference_mode()
def measure(bundle, root, scales, period=6):
    demo = Windows(root, "val", "taught")
    if digest(root / "index.json") != bundle.info["data_hash"]:
        raise ValueError(
            "Pass the original training data, including its validation fold."
        )
    loader = DataLoader(demo, 64, num_workers=2)
    rng = torch.Generator().manual_seed(71)
    results = {s: defaultdict(list) for s in scales}
    model, device = bundle.net, bundle.device
    for x in loader:
        q = x["q"].to(device)
        ctx = model.encode(x["rgb"].to(device), q, x["text"].to(device))
        noise = torch.randn(len(q), 4, model.cfg.horizon, ACTION_DIM, generator=rng).to(
            device
        )
        target = x["action"].to(device)
        for s in scales:
            a = model.propose(ctx, q, noise * s)
            chosen = model.logits(ctx, q, a).argmax(-1)
            rank = a[torch.arange(len(q), device=device), chosen]
            err = (
                (torch.stack([a[:, 0], rank], 1) - target[:, None])
                .abs()[:, :, :period]
                .reshape(len(q), 2, period, 2, 7)
            )
            stats = torch.stack(
                [err[..., :6].mean((2, 3, 4)), err[..., 6].mean((2, 3))], -1
            )
            for task, row in zip(x["task"], stats.tolist(), strict=True):
                results[s][task].append(row)
    avg = {}
    for s, values in results.items():
        tasks = {k: np.mean(v, axis=0).tolist() for k, v in sorted(values.items())}
        avg[s] = dict(per_task=tasks, macro=np.mean(list(tasks.values()), 0).tolist())
    return dict(
        sha256=bundle.info["weights_sha256"],
        period=period,
        n=len(demo),
        axes=[["first", "rank"], ["arm_mae_rad", "gripper_mae"]],
        metrics=avg,
        selected=min(scales, key=lambda s: avg[s]["macro"][1][0]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = measure(Bundle(args.checkpoint), args.data, [1.0, 0.5, 0.25])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print("Selected standard deviation", result["selected"])


if __name__ == "__main__":
    main()
