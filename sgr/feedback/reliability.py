"""Calibrate abstention on independent real-world-action forks in simulation."""

import argparse
from pathlib import Path

import numpy as np

from ..robotwin.scene import save
from . import manifest_hash
from .scenes import read


def fit(cases):
    """One split on observation support. Ties favor retaining more trajectories."""
    if not cases or not all(
        row["inliers"] >= 8 and row["difference"] in (-1, 0, 1) for row in cases
    ):
        raise ValueError("Invalid paired examples")
    values = np.unique([row["inliers"] for row in cases])
    # Use midpoints so a boundary is not attached to a single observed count.
    candidates = [
        8,
        *((values[1:] + values[:-1] + 1) // 2).tolist(),
        int(values[-1] + 1),
    ]
    scores = [
        sum(r["difference"] for r in cases if r["inliers"] >= k) for k in candidates
    ]
    return {
        "feature": "inliers",
        "minimum": candidates[int(np.argmax(scores))],
        "n": len(cases),
        "evidence": manifest_hash(cases),
        "candidates": candidates,
        "scores": scores,
    }


def approve(model, info):
    return bool(info and info["inliers"] >= model["minimum"])


def train(field):
    refs = {row["stem"]: Path(row["ref"]) for row in read(field / "development.json")}
    cases = []
    for subset, folder in [("dev", "dev_flow"), ("eval", "flow")]:
        paths = sorted((field / folder).glob("*.json"))
        if len(paths) != (500 if subset == "dev" else 200):
            raise ValueError("Incomplete motion screen")
        for f in paths:
            d = read(f)
            if not d["action"]:
                continue
            original = read(
                refs[f.stem] if subset == "dev" else field / "eval/release" / f.name
            )
            trial = read(field / subset / "follow" / f.name)
            if (
                trial["events"][1]["motion"] != d["info"]
                or trial["rgb"] != original["rgb"]
            ):
                raise ValueError("Unpaired motion data")
            cases.append(
                {
                    "stem": f.stem,
                    "inliers": d["info"]["inliers"],
                    "difference": int(trial["success"]) - int(original["success"]),
                }
            )
    return fit(cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--field", type=Path, default=Path("runs/field"))
    p.add_argument("--root", type=Path, default=Path("runs/pursuit"))
    args = p.parse_args()
    model = train(args.field)
    path = args.root / "support.json"
    if path.exists() and read(path) != model:
        raise ValueError("Calibration changed")
    save(path, model)
    print("Motion support", model, manifest_hash(model))
