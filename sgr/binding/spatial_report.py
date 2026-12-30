"""Audit the exact independent prefixes and matched native outcomes."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from ..robotwin.scene import save
from .evaluate import read, sha
from .outcomes import Hands, check, errors, publish, references, summary
from .report import paired
from .spatial_decode import TAGS


def report(root, source):
    calibration = read(root / "calibration.json")
    registry = read(root / "hashes.json")
    for name, info in calibration["runs"].items():
        weights = root / "models" / name / "model.safetensors"
        if hashlib.sha256(weights.read_bytes()).hexdigest() != info["sha"]:
            raise ValueError("Changed weights")
    if calibration["trials"] != list(TAGS) or len(registry) != 100:
        raise ValueError("Need the complete generation cohort")
    hands = Hands()
    rows, scenes, trials = [], [], []
    tags = ("release", "attention", *TAGS)
    for path in sorted((source / "scenes/generation").glob("*/*/scene.json")):
        scene, ref, target = references(path, hands)
        if scene["start"] not in (1280000, 1280100):
            raise ValueError("Unknown split")
        stem = f"{scene['task']}-{scene['start']}"
        cases = {}
        for tag in tags:
            original = source if tag not in TAGS else root
            row, actual = check(original, scene, tag)
            if (
                row["delay"]
                or row["interventions"]
                or row["limit"] != scene["limit"]
                or (not row["success"] and len(actual) != scene["limit"])
            ):
                raise ValueError("Not a full, nominal episode")
            planned = actual
            if tag != "release":
                planned = np.load(original / "prefix" / tag / (stem + ".npy"))
                if (
                    planned.shape != (48, 14)
                    or not np.isfinite(planned).all()
                    or (tag in TAGS and sha(planned) != registry[stem][tag])
                ):
                    raise ValueError("Different predicted actions")
            if tag in TAGS:
                cases[tag] = row
            rows.append(
                dict(
                    task=scene["task"],
                    start=scene["start"],
                    seed=scene["seed"],
                    tag=tag,
                    success=int(row["success"]),
                    steps=len(actual),
                    actions=row["commands"],
                    **errors(hands, planned, ref, target),
                )
            )
        trials.append(cases)
        scenes.append(scene)
    if len(scenes) != 100 or len({s["task"] for s in scenes}) != 50:
        raise ValueError("Unpaired test starts")
    groups = [
        frozenset((a["rgb"], b["rgb"]))
        for a, b in zip(scenes[::2], scenes[1::2], strict=True)
        if a["task"] == b["task"] and a["start"] < b["start"]
    ]
    bytag = {k: [r for r in rows if r["tag"] == k] for k in tags}
    hit = {
        k: np.array([r["success"] for r in subset], bool).reshape(-1, 2)
        for k, subset in bytag.items()
    }
    measures = {
        k: dict(**summary(subset), success=int(hit[k].sum()))
        for k, subset in bytag.items()
    }
    comparisons = {
        k: {ref: paired(hit[k], hit[ref], groups) for ref in tags if ref != k}
        for k in TAGS
    }
    data = {
        "format": "sgr-spatial-1",
        "layouts": len(scenes),
        "new_rollouts": len(trials) * len(TAGS),
        "calibration": calibration,
        "measurements": measures,
        "comparisons": comparisons,
    }
    save(root / "report.json", data)
    with (root / "episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    publish(root, scenes, list(TAGS), trials)
    print(measures, comparisons["grounded"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/spatial"))
    p.add_argument("--source", type=Path, default=Path("runs/generation"))
    args = p.parse_args()
    report(args.root, args.source)
