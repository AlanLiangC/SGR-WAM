"""Verify full paired episodes, prefix locks and unperturbed development interventions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..feedback import RELEASE, manifest_hash
from ..feedback.branch import cohort
from ..feedback.field import (
    DEV_MODES,
    EARLY_MODES,
    align,
    conflict,
    displaced,
    due,
    forecast,
    guide,
    horizon,
    load_anchor,
    reach,
    retreat,
)
from ..feedback.support import Support
from ..robotwin.scene import save
from ..robotwin.scene import sha as digest
from .evaluate import read, sha
from .outcomes import Hands, check, errors, references, summary
from .report import counts, paired

TAGS = ("release", "matched", "spatial")


def tally(cases):
    a, b = np.array(cases, dtype=bool).reshape(-1, 2).T
    return dict(
        eligible=len(a), baseline=int(b.sum()), success=int(a.sum()), **counts(a, b)
    )


def validate_dev(root, job, tag, source, prior, a, proposal):
    stem = job["stem"]
    out = root / "dev" / tag / stem
    trial = read(out.with_suffix(".json"))
    u = np.load(out.with_suffix(".npy"))
    check_episode(trial, u, source, tag)
    at = 24 if tag in EARLY_MODES else 48 if tag == "align" else job["delay"]
    if sha(prior) != source["commands"] or not np.array_equal(prior[:at], u[:at]):
        raise ValueError("Changed earlier actions")
    interventions = [e for e in trial["events"] if e["retry"]]
    if len(interventions) != 1 or trial["interventions"] != 1:
        raise ValueError("Expected one intervention")
    event = interventions[0]
    with (
        np.load(Path(job["ref"]).with_suffix(".npz")) as raw,
        np.load(out.with_suffix(".npz")) as state,
    ):
        if any(
            not np.array_equal(state[k][:n], raw[k][:n])
            for k, n in [("q", at // 8 + 1), ("dz", at)]
        ):
            raise ValueError("Different history before intervention")
        q, home = state["q"][at // 8], state["q"][0]
        if sha(home) != a["q"]:
            raise ValueError("Wrong anchor input")
        if tag in EARLY_MODES:
            plan = guide(proposal, q, 24 if tag == "short" else 72)
        elif tag == "align":
            plan = align(proposal, q)
        else:
            plan = {"return": retreat, "reach": reach}[tag](prior[:at], home)
    if (event["mode"], event["step"], event["plan"]) != (
        tag,
        at,
        sha(plan),
    ) or not np.array_equal(u[at : at + len(plan)], plan[: len(u) - at]):
        raise ValueError("Changed intervention")
    return trial["success"], source["success"]


def check_episode(trial, u, scene, tag):
    if any(
        trial[k] != scene[k]
        for k in ("seed", "start", "task", "limit", "rgb", "instruction", "initial")
    ):
        raise ValueError("Different start")
    if (
        trial["tag"],
        trial["weights"],
        trial["branch"],
        trial["pulse"],
        trial["delay"],
    ) != (tag, RELEASE, "normal", None, None):
        raise ValueError("Unexpected protocol")
    if (
        trial["steps"] != len(u)
        or not 0 < len(u) <= scene["limit"]
        or not trial["success"]
        and len(u) != scene["limit"]
        or trial["commands"] != sha(u)
        or u.shape != (len(u), 14)
        or not np.isfinite(u).all()
    ):
        raise ValueError("Incomplete episode")


def development(root):
    jobs = read(root / "development.json")
    clock = horizon(read(Path("cache/rt50/index.json")))
    support = Support()
    if len({j["stem"] for j in jobs}) != 500 or len(jobs) != 500:
        raise ValueError("Incomplete development set")
    trials = {k: [] for k in DEV_MODES + EARLY_MODES}
    flagged = {}
    for job in jobs:
        key = job["stem"]
        a, proposal = load_anchor(root, key, True)
        path = Path(job["ref"])
        prior = np.load(path.with_suffix(".npy"))
        source = read(path)
        early = due(displaced(a, prior[48:72], support))
        late = len(prior) > clock[a["inferred"]]
        anticipated = conflict(forecast(a, proposal, prior[:24], prior[24:48]))
        if (job["early"], job["late"], job["anticipated"], job["delay"]) != (
            early,
            late,
            anticipated,
            clock[a["inferred"]],
        ):
            raise ValueError("Changed selection")
        if (
            a["rgb"] != source["rgb"]
            or a["caption"] != digest(source["instruction"].encode())
            or source["weights"] != RELEASE
        ):
            raise ValueError("Wrong development inputs")
        if anticipated:
            flagged[key] = source["task"]
        for tag, outcomes in trials.items():
            trigger = (
                anticipated if tag in EARLY_MODES else early if tag == "align" else late
            )
            if trigger:
                outcomes.append(
                    validate_dev(root, job, tag, source, prior, a, proposal)
                )
    drift = [read(p) for p in sorted((root / "drift").glob("*.json"))]
    eligible = {
        j["stem"] for j in jobs if j["stem"].split("-")[0] in set(flagged.values())
    }
    if {f"{d['task']}-{d['start']}" for d in drift} != eligible:
        raise ValueError("Incomplete stationary controls")
    controls = {}
    for flag in (True, False):
        subset = [d for d in drift if d["trigger"] == flag]
        stats = {"cases": len(subset), "baseline": sum(d["reference"] for d in subset)}
        for i, step in enumerate((8, 16, 24, 32)):
            rows = [d["measurements"][i] for d in subset]
            if any(r["step"] != step for r in rows):
                raise ValueError("Changed observation time")
            mm = [r["idle_mm"] for r in rows]
            seconds = [
                r["ticks"] * d["timestep"] for d, r in zip(subset, rows, strict=True)
            ]
            stats[str(step)] = {
                "mm": [min(mm), max(mm)],
                "seconds": np.round([min(seconds), max(seconds)], 4).tolist(),
                "max_difference_mm": max(r["error_mm"] for r in rows),
            }
        controls["flagged" if flag else "unflagged"] = stats
    return {
        "n": len(jobs),
        "tests": {k: tally(v) for k, v in trials.items()},
        "equal_duration": controls,
    }


def records(root):
    tasks = read(Path("cache/rt50/index.json"))["tasks"]
    locked = read(root / "confirmation.json")
    if (
        len(locked["records"]) != 200
        or locked["spatial"]
        != read(Path("runs/spatial/calibration.json"))["chosen"]["grounded"]
        or locked["previous"]
        != read(Path("runs/generation/calibration.json"))["temperature"]["attention"]
    ):
        raise ValueError("Changed calibration")
    before = set()
    for folder in ("generalization", "feedback", "generation", "branch"):
        for f in (Path("runs") / folder / "scenes").glob("*/*/*/scene.json"):
            s = read(f)
            before.add((s["task"], s["rgb"]))
    seen = set()
    hands = Hands()
    rows = []
    records = []
    signatures = set()
    for job in sorted(cohort(tasks, 1300000), key=lambda r: (r["task"], r["start"])):
        task, start = job["task"], job["start"]
        key = f"{task}-{start}"
        path = root / "scenes/branch" / task / str(start) / "scene.json"
        scene, ref, target = references(path, hands)
        if (
            any(scene[k] != v for k, v in job.items())
            or not scene["expert_success"]
            or scene["seed"] != start + len(scene["rejected"])
        ):
            raise ValueError("Changed split")
        identity = task, scene["rgb"]
        if identity in before or identity in seen:
            raise ValueError(f"Repeated layout {key}")
        seen.add(identity)
        a, _ = load_anchor(root, key, False)
        signatures.add(a["signature"])
        lock = locked["records"][key]
        if (
            any(a[k] != lock[k] for k in ("inferred", "caption", "rgb"))
            or a["q"] != scene["initial"]["q"]
            or scene["rgb"] != a["rgb"]
            or sha(np.load(path.with_name("rgb.npy"))) != scene["rgb"]
            or a["caption"] != digest(scene["instruction"].encode())
        ):
            raise ValueError("Changed input")
        clips = {}
        for tag in TAGS:
            trial, u = check(root, scene, tag)
            check_episode(trial, u, scene, tag)
            if trial["interventions"]:
                raise ValueError("Unexpected intervention")
            if tag != "release":
                p = np.load(root / "prefix" / tag / (key + ".npy"))
                if (
                    p.shape != (48, 14)
                    or not np.isfinite(p).all()
                    or sha(p) != lock[tag]
                ):
                    raise ValueError("Changed prefix")
            else:
                if trial["events"][0]["signature"] != a["signature"]:
                    raise ValueError("Wrong first frame")
                p = u
            rows.append(
                dict(
                    task=task,
                    start=start,
                    seed=scene["seed"],
                    inferred=a["inferred"],
                    tag=tag,
                    success=int(trial["success"]),
                    steps=len(u),
                    actions=trial["commands"],
                    **errors(hands, p, ref, target),
                )
            )
            clips[tag] = {
                "clip": f"field-{tag}--{key}",
                "success": trial["success"],
                "steps": len(u),
            }
        records.append(
            {
                "task": task,
                "start": start,
                "seed": scene["seed"],
                "prompt": scene["instruction"],
                "inferred": a["inferred"],
                "rgb": scene["rgb"],
                "clips": clips,
            }
        )
    if len(signatures) != 1 or len(seen) != 200:
        raise ValueError("Incomplete locked comparison")
    return (
        rows,
        records,
        {"anchor": signatures.pop(), "prefixes": manifest_hash(locked)},
    )


def report(root):
    rows, cases, signature = records(root)
    groups = [
        frozenset(d["rgb"] for d in cases[i : i + 4]) for i in range(0, len(cases), 4)
    ]
    bytag = {k: [r for r in rows if r["tag"] == k] for k in TAGS}
    hit = {
        k: np.array([r["success"] for r in subset], bool).reshape(-1, 4)
        for k, subset in bytag.items()
    }
    measures = {
        k: dict(**summary(subset), success=int(hit[k].sum()))
        for k, subset in bytag.items()
    }
    comparisons = {
        k: paired(hit["spatial"], hit[k], groups) for k in ("matched", "release")
    }
    print(measures, comparisons, flush=True)
    output = {
        "format": "sgr-field-1",
        "layouts": len(cases),
        "unique_images": len({d["rgb"] for d in cases}),
        "inferred": sum(d["inferred"] == d["task"] for d in cases),
        "signature": signature,
        "measurements": measures,
        "comparisons": comparisons,
        "development": development(root),
    }
    save(root / "report.json", output)
    with (root / "episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (root / "dashboard").mkdir(exist_ok=True)
    save(
        root / "dashboard/choice.json",
        {"format": "sgr-choice-1", "signature": signature, "records": cases},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/field"))
    p.add_argument("--development", action="store_true")
    args = p.parse_args()
    if args.development:
        print(json.dumps(development(args.root)))
    else:
        report(args.root)
