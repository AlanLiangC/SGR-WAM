"""Audit paired physical branches and publish only complete comparisons."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from ..feedback import RELEASE, manifest_hash
from ..feedback.branch import PAIRED, REPAIRS, cohort, pool, risk
from ..feedback.support import ACQUISITION_GAP, Support
from ..robotwin.scene import save
from .choice import score
from .evaluate import read, sha
from .report import counts, paired


def load(root, tag, scene):
    stem = f"{scene['task']}-{scene['start']}"
    src = root / "eval" / tag / stem
    row = read(src.with_suffix(".json"))
    if any(
        row[k] != scene[k]
        for k in (
            "initial",
            "rgb",
            "seed",
            "start",
            "instruction",
            "task",
            "limit",
            "split",
        )
    ):
        raise ValueError(f"Unpaired record {src}")
    cmd = np.load(src.with_suffix(".npy"))
    if (row["weights"], row["tag"], row["branch"], row["pulse"], row["delay"]) != (
        RELEASE,
        tag,
        "normal",
        None,
        None,
    ):
        raise ValueError(f"Changed conditions {src}")
    if (
        sha(cmd) != row["commands"]
        or cmd.shape != (row["steps"], 14)
        or not np.isfinite(cmd).all()
    ):
        raise ValueError(f"Corrupt controls {src}")
    if len(cmd) > scene["limit"] or (not row["success"] and len(cmd) != scene["limit"]):
        raise ValueError("Premature termination")
    if src.with_suffix(".mp4").stat().st_size < 1000:
        raise ValueError("Missing replay")
    if [e["step"] for e in row["events"]] != list(range(0, len(cmd), 8)):
        raise ValueError("Bad policy clock")
    with np.load(src.with_suffix(".npz")) as f:
        data = dict(f)
    for rgb, event in zip(data["rgb"], row["events"][::3]):
        if event["input_rgb"] != sha(rgb):
            raise ValueError("Wrong image input")
    return row, cmd, data


def verify_route(arm, trial, model, scale):
    row, cmd, data = trial
    event = row["events"][3]
    gap = float(score(model, event["comparison"]))
    chosen = gap > 0 and event["confidence"] >= model["minimum_margin"]
    pool_route = chosen != (arm == "other")
    if (
        event["ranker"] != manifest_hash(model)
        or abs(gap - event["preference"]) > 1e-8
        or chosen != event["select_pool"]
        or event["route"] != ("pool" if pool_route else "release")
    ):
        raise ValueError("Different decision policy")
    proposals = data["proposals"]
    variants = [
        np.vstack((proposals[0, 0], chunk))
        for chunk in (proposals[1, 0], pool(proposals[1], scale))
    ]
    if sha(np.stack(variants)) != event["options_sha"] or row["interventions"]:
        raise ValueError("Unexpected action candidates")
    blocks = []
    for i, (acts, e) in enumerate(zip(proposals, row["events"][::3], strict=True)):
        n = 5 if i == 1 or i > 1 and pool_route else 1
        if (
            e["samples"] != n
            or e["euler_steps"] != 10 * n
            or sha(acts[0]) != e["candidate"]
        ):
            raise ValueError("Unexpected sampling")
        blocks.append(pool(acts, scale) if pool_route and i else acts[0])
    if not np.array_equal(np.concatenate(blocks)[: len(cmd)], cmd):
        raise ValueError("Executed commands differ from chosen branch")
    return event


def guard_outcome(root, scene, trial, scale, support, plan):
    """A new simulation is needed only if the guard changes a command."""
    identity = f"{scene['task']}-{scene['start']}"
    ref, initial, old = trial
    info = risk(ref["events"][:7], old["proposals"][:3], support, scale)
    eligible = bool(info and info["gap"] >= ACQUISITION_GAP)
    if (
        plan["threshold"] != ACQUISITION_GAP
        or plan["scores"][identity] != info
        or eligible != (identity in plan["retry"])
    ):
        raise ValueError("Guard plan does not reproduce")
    if not eligible:
        return ref
    row, cmd, new = load(root, "guard", scene)
    if not np.array_equal(initial[:48], cmd[:48]):
        raise ValueError("Changed command prefix")
    for key, n in (("q", 7), ("rgb", 3), ("dz", 48), ("proposals", 3)):
        if not np.array_equal(old[key][:n], new[key][:n]):
            raise ValueError(f"Changed guard input {key}")
    for key in (
        "options_sha",
        "comparison",
        "inferred",
        "route",
        "confidence",
        "ranker",
    ):
        if ref["events"][3][key] != row["events"][3][key]:
            raise ValueError("Changed routing")
    contact = row["events"][6]
    if (
        any(contact[k] != v for k, v in info.items())
        or not contact["retry"]
        or not contact.get("caption")
        or row["interventions"] != 1
    ):
        raise ValueError("Unexpected correction")
    back = np.vstack((new["q"][3], cmd[24:47]))[::-1]
    for i, acts in enumerate(new["proposals"][2:], 2):
        block = cmd[24 * i : 24 * (i + 1)]
        if not np.array_equal(block, (back if i == 2 else acts[0])[: len(block)]):
            raise ValueError("Different corrective action")
    return row


def paired_start(root, scene, model, scale, *, support=None, plan=None):
    trials = [load(root, tag, scene) for tag in PAIRED]
    events = [
        verify_route(tag, trial, model, scale)
        for tag, trial in zip(PAIRED, trials, strict=True)
    ]
    a, b = events
    if any(
        a[k] != b[k]
        for k in (
            "ranker",
            "inferred",
            "select_pool",
            "input_rgb",
            "options_sha",
            "comparison",
        )
    ):
        raise ValueError("Decision input changed")
    (_, u, x), (_, v, y) = trials
    for left, right in [
        (u[:24], v[:24]),
        (x["q"][:4], y["q"][:4]),
        (x["dz"][:24], y["dz"][:24]),
        (x["proposals"][:2], y["proposals"][:2]),
        (x["rgb"][:2], y["rgb"][:2]),
    ]:
        if not np.array_equal(left, right):
            raise ValueError("Physical branch conditions differ")
    results = {"rank": trials[0][0], a["route"]: trials[0][0], b["route"]: trials[1][0]}
    if set(results) != {"rank", "pool", "release"}:
        raise ValueError("Need both routes")
    fields = {
        "task": scene["task"],
        "start": scene["start"],
        "seed": scene["seed"],
        "inferred": a["inferred"],
        "confidence": round(a["confidence"], 6),
        "preference": round(a["preference"], 9),
        "route": a["route"],
        "observed": a["input_rgb"],
        "options": a["options_sha"],
    }
    if support is not None:
        results["guard"] = guard_outcome(root, scene, trials[0], scale, support, plan)
        fields["guard_retry"] = int(results["guard"]["tag"] == "guard")
    for k in results:
        fields[k] = int(results[k]["success"])
        fields[k + "_steps"] = results[k]["steps"]
    return fields, results


def acquired(root):
    cases = [r for r in read(root / "sources.json") if r["gap"] >= ACQUISITION_GAP]
    report = {}
    for tag in REPAIRS:
        outcomes = []
        for ref in cases:
            scene = read(Path(ref["scene"]) / "scene.json")
            row, cmd, arr = load(root, tag, scene)
            original = Path(ref["log"])
            original_cmd = np.load(original.with_suffix(".npy"))
            with np.load(original.with_suffix(".npz")) as raw:
                if not np.array_equal(raw["q"][:7], arr["q"][:7]):
                    raise ValueError("Changed pre-repair joint targets")
            if not np.array_equal(original_cmd[:48], cmd[:48]) or not np.array_equal(
                original_cmd[48:72], arr["proposals"][2, 0]
            ):
                raise ValueError("Different nominal prefix")
            if row["interventions"] != 1 or not row["events"][6]["retry"]:
                raise ValueError("Missing repair")
            outcomes.append((ref["success"], row["success"]))
        base, y = np.asarray(outcomes, dtype=bool).T
        report[tag] = {
            "n": len(y),
            "reference": int(base.sum()),
            "success": int(y.sum()),
            **counts(y, base),
        }
    return report


def summarize(rows, scenes):
    groups = [
        frozenset(s["rgb"] for s in scenes[i : i + 4]) for i in range(0, len(rows), 4)
    ]
    hit = {
        key: np.array([r[key] for r in rows], bool).reshape(-1, 4)
        for key in ("release", "pool", "rank", "guard")
    }
    comparison = {
        a + "-" + b: paired(hit[a], hit[b], groups)
        for a, b in (
            ("rank", "release"),
            ("pool", "release"),
            ("rank", "pool"),
            ("guard", "rank"),
            ("guard", "release"),
        )
    }
    modes = np.array([r["route"] == "pool" for r in rows])
    retry = sum(r["guard_retry"] for r in rows)
    return {
        "layouts": len(rows),
        "unique_images": len({s["rgb"] for s in scenes}),
        "tasks": len(groups),
        "episodes": len(rows) * 2 + retry,
        "guard_retry": retry,
        "success": {k: int(v.sum()) for k, v in hit.items()},
        "comparisons": comparison,
        "route_pool": int(modes.sum()),
        "intent_correct": sum(r["inferred"] == r["task"] for r in rows),
        "different": int((hit["pool"] != hit["release"]).sum()),
        "either": int((hit["pool"] | hit["release"]).sum()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/branch"))
    args = p.parse_args()
    root = args.root
    meta = read(Path("cache/rt50/index.json"))
    model = read(root / "ranker.json")
    for key, path in (("training", "previous.json"), ("intent", "intent.safetensors")):
        if model[key] != hashlib.sha256((root / path).read_bytes()).hexdigest():
            raise ValueError("Changed training records")
    scale = np.array(meta["stats"]["q_std"], np.float32)
    support, plan = Support(), read(root / "guard.json")
    cases = sorted(cohort(meta["tasks"]), key=lambda r: (r["task"], r["start"]))
    historical = {
        (v["task"], v["rgb"])
        for run in ("generation", "feedback", "generalization")
        for f in (Path("runs") / run / "scenes").glob("*/*/*/scene.json")
        for v in (read(f),)
    }
    scenes, rows, records = [], [], []
    for case in cases:
        task, start = case["task"], case["start"]
        scene = read(root / "scenes/branch" / task / str(start) / "scene.json")
        if (task, scene["rgb"]) in historical or any(
            scene[k] != v for k, v in case.items()
        ):
            raise ValueError("Unexpected test layout")
        item, results = paired_start(
            root, scene, model, scale, support=support, plan=plan
        )
        scenes.append(scene)
        rows.append(item)
        clips = {
            k: {
                "success": r["success"],
                "steps": r["steps"],
                "clip": f"branch-{r['tag']}--{task}-{start}",
                "resets": [e["step"] for e in r["events"] if e["retry"]],
            }
            for k, r in results.items()
        }
        records.append(
            {
                "task": task,
                "start": start,
                "seed": scene["seed"],
                "prompt": scene["instruction"],
                "route": item["route"],
                "inferred": item["inferred"],
                "clips": clips,
            }
        )
    report = {
        "format": "sgr-choice-1",
        "model": model,
        "signature": manifest_hash(model),
        "repairs": acquired(root),
        **summarize(rows, scenes),
    }
    save(root / "report.json", report)
    with (root / "episodes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    path = root / "dashboard"
    path.mkdir(exist_ok=True)
    save(
        path / "choice.json",
        {
            "format": "sgr-choice-1",
            "signature": report["signature"],
            "records": records,
        },
    )
    print(json.dumps(report["success"]), json.dumps(report["comparisons"]))


if __name__ == "__main__":
    main()
