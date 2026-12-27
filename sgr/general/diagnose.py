"""Evaluate the actual measured action windows without merging them into training data."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from .data import index, split_for, validate
from .evaluate import scores
from .policy import Bundle, digest


def paired(records, name):
    """Within a source demonstration and exact decision time, count only discordant labels."""
    contrast = []
    for key, d in records.items():
        if "match" not in d or name not in d:
            continue
        a, b = d["match"], d[name]
        if a[0] == b[0]:
            continue
        diff = (a[0] - b[0]) * (a[1] - b[1])
        contrast.append((key[0], float(diff)))
    if not contrast:
        return {"n": 0, "sources": 0, "accuracy": None}
    v = np.array([d for _, d in contrast])
    return dict(
        n=len(v),
        sources=len({k for k, _ in contrast}),
        accuracy=float(np.mean((v > 0) + 0.5 * (v == 0))),
        mean_margin=float(v.mean()),
    )


@torch.inference_mode()
def check(model, paths, split, meta):
    observed = defaultdict(list)
    contexts = defaultdict(lambda: defaultdict(dict))
    recovery = defaultdict(lambda: defaultdict(dict))
    seen = set()
    sources = {
        (e["task"], e["id"]): e["split"]
        for e in meta["episodes"]
        if e["source"] == "demo"
    }
    train = {
        (e["task"], e.get("seed"), e.get("layout"))
        for e in meta["episodes"]
        if e["split"] == "train" and e["source"] == "rollout"
    }
    net, device = model.net, model.device
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            info = json.loads(f["metadata"].item())
            task = info["task"]
            if split_for(task, seed=info["seed"], heldout=meta["holdout"]) != split:
                continue
            if (task, info["seed"], info["layout"]) in train:
                raise ValueError(f"Training layout in evaluation {path}")
            key = (task, info["id"])
            if key in seen:
                raise ValueError(f"Duplicate episode {key}")
            seen.add(key)
            source = info.get("source_demo")
            if source and sources[task, source] != split:
                raise ValueError(f"Wrong source fold {source}")
            if not (
                info["horizon"] == net.cfg.horizon
                and (
                    info["objective"] == model.info["objective"]
                    or (
                        task == "press_by_number"
                        and info["objective"] == "native"
                        and model.info["objective"] == "progress"
                    )
                )
            ):
                raise ValueError("Different objective or horizon")
            rows = f["rows"]
            validate(rows)
            x = rows[rows["y"] >= 0]
        if not len(x):
            continue
        rgb = torch.tensor(x["rgb"].copy(), device=device)
        q = torch.tensor(x["q"].copy(), device=device)
        action = torch.tensor(x["action"].copy(), device=device)
        vector = model.vector(info["instruction"])[None].expand(len(q), -1)
        ctx = net.encode(rgb, q, vector)
        p = net.logits(ctx, q, action[:, None]).sigmoid()[:, 0].tolist()
        for y, prob, t in zip(x["y"].tolist(), p, x["start"].tolist(), strict=True):
            arm = info["policy"]
            if info.get("recovery"):
                if t == info["decision_at"]:
                    condition, command = arm.split("_")
                    recovery[task][source, condition][command] = (y, prob)
                continue
            observed[task].append((y, prob, info["mode"]))
            if source:
                contexts[task][source, t][arm] = (y, prob)

    report = {}
    for task, data in sorted(observed.items()):
        groups = {}
        for kind in ("all", "collect", "replay"):
            pairs = [(y, p) for y, p, k in data if k == kind or kind == "all"]
            if pairs:
                groups[kind] = scores(*zip(*pairs))
        groups["paired"] = {
            v: paired(contexts[task], v)
            for v in ("offset", "open", "hold")
            if any(v in d for d in contexts[task].values())
        }
        report[task] = groups
    if not report and not recovery:
        raise ValueError(f"No outcomes in {split}")

    def macro(k):
        xs = [v["all"][k] for v in report.values() if v["all"].get(k) is not None]
        return float(np.mean(xs)) if xs else None

    return dict(
        sha256=model.info["weights_sha256"],
        split=split,
        episodes=len(seen),
        macro_auc=macro("auc"),
        macro_brier=macro("brier"),
        tasks=report,
        retry_choices={task: choices(d) for task, d in recovery.items()},
    )


def choices(data):
    # Replay each option in its own reset. Selection must use scores on the same
    # observation, so the deployed control test is run by replay.py directly.
    result = {}
    for kind in ("normal", "miss"):
        items = [x for (_, cond), x in data.items() if cond == kind]
        if not items:
            continue
        result[kind] = {k: sum(d[k][0] for d in items) for k in ("continue", "retry")}
        result[kind]["n"] = len(items)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--split", choices=("val", "test"), required=True)
    p.add_argument("--rollouts", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    model = Bundle(args.checkpoint)
    if model.info["mode"] != "joint" or model.info["data_hash"] != digest(
        args.data / "index.json"
    ):
        raise ValueError("Use the original data manifest for this joint checkpoint")
    audit = check(
        model,
        sorted(p for root in args.rollouts for p in root.rglob("*.npz")),
        args.split,
        index(args.data),
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    print(
        args.checkpoint,
        args.split,
        "mean AUC",
        audit["macro_auc"],
        "mean Brier",
        audit["macro_brier"],
    )


if __name__ == "__main__":
    main()
