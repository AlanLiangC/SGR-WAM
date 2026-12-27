"""Separate action generation from outcome-based selection in controlled physics trials."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from .policy import Bundle


def load_pairs(root, seed):
    pairs = defaultdict(dict)
    for path in sorted(root.rglob("*.json")):
        r = json.loads(path.read_text())
        if r.get("seed") != seed or not r.get("recovery"):
            continue
        condition, arm = r["policy"].split("_")
        key = r["task"], r["layout"], r["source_demo"], condition
        if (
            arm in pairs[key]
            or r["decision_at"] != 48
            or r["steps"] != 72
            or r["decisions"][-1]["start"] != 48
        ):
            raise ValueError(f"Repeated or incomplete probe {path}")
        pairs[key][arm] = (path, r)
    if not pairs:
        raise ValueError(f"No matching recovery trials for seed {seed}")
    return pairs


def label(record):
    return record["decisions"][-1]["observed"]


def height(record):
    a = record["decisions"][0]["before"][4:]
    b = record["decisions"][-1]["before"][4:]
    return float(np.max(np.subtract(b, a)))


def window(path):
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as f:
        rows = f["rows"]
    if rows[-1]["start"] != 48:
        raise ValueError("Missing decision window")
    return rows[-1]


@torch.inference_mode()
def evaluate_options(model, pairs):
    # One identical input for both actions. Outcomes are from separate physical
    # executions under nominally identical initial conditions, not exact clones.
    result = []
    for key, arms in sorted(pairs.items()):
        base, meta = arms["continue"]
        alt, other = arms["retry"]
        x, y = window(base), window(alt)
        if (
            meta["instruction"] != other["instruction"]
            or meta["selection"]
            or other["selection"]
        ):
            raise ValueError("Expected two forced alternatives")
        q = torch.tensor(x["q"][None], device=model.device)
        rgb = torch.tensor(x["rgb"][None], device=model.device)
        vector = model.vector(meta["instruction"])[None]
        act = torch.tensor(
            np.stack([x["action"], y["action"]])[None], device=model.device
        )
        pred = (
            model.net.logits(model.net.encode(rgb, q, vector), q, act)
            .sigmoid()[0]
            .tolist()
        )
        labels = [label(meta), label(other)]
        chosen = int(np.argmax(pred))
        result.append(
            dict(
                task=key[0],
                layout=key[1],
                demo=key[2],
                condition=key[3],
                pre_height=height(meta),
                scores=pred,
                selected=chosen,
                first=labels[0],
                retry=labels[1],
                rank=labels[chosen],
                best=max(labels),
            )
        )
    return result


def physical(pairs, generated):
    a, b = ("first", "guided") if generated else ("continue", "rank")
    result = []
    for key, arms in sorted(pairs.items()):
        _, meta = arms[a]
        _, other = arms[b]
        select = other["selection"]
        if (
            select["checkpoint"] != meta["selection"]["checkpoint"]
            or select["selected"] != int(np.argmax(select["scores"]))
            or meta["selection"]["selected"] != 0
            or len(select["scores"]) != (4 if generated else 2)
        ):
            raise ValueError("Expected two arms from one model with matching options")
        result.append(
            dict(
                task=key[0],
                layout=key[1],
                demo=key[2],
                condition=key[3],
                pre_height=height(meta),
                rank_pre_height=height(other),
                scores=select["scores"],
                selected=select["selected"],
                first=label(meta),
                rank=label(other),
            )
        )
    return result


def summarize(records):
    counts = {}
    for condition in ("normal", "miss"):
        for task in ["all", *sorted({x["task"] for x in records})]:
            rows = [
                x
                for x in records
                if x["condition"] == condition and (task == "all" or x["task"] == task)
            ]
            if not rows:
                raise ValueError(f"Missing {condition} {task}")
            counts[f"{condition}/{task}"] = dict(
                n=len(rows),
                nonfirst=sum(x["selected"] != 0 for x in rows),
                wins=sum(x["rank"] > x["first"] for x in rows),
                losses=sum(x["rank"] < x["first"] for x in rows),
                **{
                    k: sum(x[k] for x in rows)
                    for k in ("first", "rank", "retry", "best")
                    if k in rows[0]
                },
            )
    return dict(counts=counts, trials=records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--seed", type=int, choices=[0, 1, 2], required=True)
    p.add_argument(
        "--checkpoint",
        type=Path,
        help="Only for scoring the forced options on training or validation layouts",
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    pairs = load_pairs(args.input, args.seed)
    report = {"seed": args.seed}
    if args.checkpoint:
        if args.seed == 2:
            p.error("Run paired policies in the simulator on the test fold")
        model = Bundle(args.checkpoint)
        report.update(
            checkpoint=model.info["weights_sha256"],
            forced=summarize(evaluate_options(model, pairs)),
        )
    else:
        hashes = {
            r["selection"]["checkpoint"] for v in pairs.values() for _, r in v.values()
        }
        if len(hashes) != 1:
            raise ValueError("Inconsistent checkpoint")
        report.update(
            checkpoint=hashes.pop(),
            provided=summarize(physical(pairs, False)),
            generated=summarize(physical(pairs, True)),
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        {
            k: {name: n for name, n in v["counts"].items() if name.endswith("/all")}
            for k, v in report.items()
            if isinstance(v, dict)
        }
    )


if __name__ == "__main__":
    main()
