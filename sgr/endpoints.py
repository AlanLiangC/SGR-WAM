"""Describe where the coin ends up after the last short lift, for diagnosis only."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .anchor_data import slot_offset
from .report import write


def classify(success, held, xyz):
    """An approximate location, not a replacement for the benchmark's success test."""
    if success:
        return "success"
    if not held:
        return "low_at_last_check"
    if np.linalg.norm(xyz[:2]) > 50:
        return "far"
    if abs(xyz[2]) <= 10:
        return "near_lid"
    return "near_other"


def describe(path):
    info = json.loads(path.read_text())
    event = info["decisions"][-1]
    with np.load(path.with_suffix(".npz")) as data:
        xyz = (
            Rotation.from_quat(np.roll(data["bank_q"], -1))
            .inv()
            .apply(data["coin"] - data["bank"])
        )
        xyz = (xyz - slot_offset()) * 1000
        grip = data["applied"][:, 6::7]
        releases = (
            np.flatnonzero(np.any((grip[:-1] < 0.3) & (grip[1:] >= 0.3), axis=1)) + 1
        )
        late = releases[releases >= 220]
        r = int(late[-1]) if len(late) else None
    x, y, z = xyz[-1]
    return dict(
        seed=info["seed"],
        layout=info["layout"],
        policy=info["policy"],
        fault=info["fault"],
        retry=len(info["decisions"]) > 1,
        held=event["held"],
        success=info["success"],
        relay=event["relay"],
        last_release=r,
        x_at_release_mm=xyz[r, 0] if r else None,
        z_at_release_mm=xyz[r, 2] if r else None,
        end_x_mm=x,
        end_y_mm=y,
        end_z_mm=z,
        group=classify(info["success"], event["held"], xyz[-1]),
    )


def summarize(rows):
    summary = {}
    for fault in sorted(set(r["fault"] for r in rows)):
        for policy in sorted(set(r["policy"] for r in rows)):
            group = [r for r in rows if r["policy"] == policy and r["fault"] == fault]
            failed = [r for r in group if r["held"] and not r["success"]]
            final = np.array(
                [[r["end_x_mm"], r["end_y_mm"], r["end_z_mm"]] for r in failed]
            ).reshape(-1, 3)
            summary[f"{fault}_{policy}"] = dict(
                n=len(group),
                groups=dict(Counter(r["group"] for r in group)),
                held=sum(r["held"] for r in group),
                held_and_failed=len(failed),
                near_lid_by_z_mm={
                    t: int(
                        (
                            (np.linalg.norm(final[:, :2], axis=1) <= 50)
                            & (abs(final[:, 2]) <= t)
                        ).sum()
                    )
                    for t in [5, 10, 15]
                },
                drop_signalled=sum(r["last_release"] is not None for r in failed),
            )
    return summary


def report(source, output):
    rows = [describe(path) for path in sorted(source.glob("s*.json"))]
    if not rows:
        raise ValueError(source)
    with (output / "endpoints.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    stats = summarize(rows)
    write(output / "endpoints.json", stats)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    report(Path("runs/main"), Path("results/main"))
