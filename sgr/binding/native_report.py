"""Audit direct demo_clean rollouts and separate the legacy snapshot diagnostics."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from ..feedback import RELEASE, manifest_hash
from ..feedback.centering import center
from ..feedback.intercept import decide
from ..feedback.native import MODES, SPLITS, compare, eligible, parameters, starts
from ..feedback.scenes import location
from ..robotwin.scene import save
from ..robotwin.scene import sha as digest
from .evaluate import read, sha
from .field_report import check_episode
from .outcomes import Hands, check, errors, references, summary
from .report import paired


def stationary(root):
    """No commands from either policy. Match the physical duration in simulator ticks."""
    tests = {}
    for path in sorted((root / "fresh").glob("*.json")):
        direct = read(path)
        snap = read(root / "drift" / path.name)
        ref = read(root / "dev_anchor" / path.name)
        scene = read(Path(ref["scene"]) / "scene.json")
        if (
            scene["seed"] != direct["seed"]
            or scene["task"] != snap["task"]
            or scene["start"] != snap["start"]
            or direct["trigger"] != snap["trigger"]
        ):
            raise ValueError("Different stationary test case")
        before = snap["measurements"]
        after = direct["measurements"]
        if len(before) != 4:
            raise ValueError("Incomplete control")
        for i, (s, d) in enumerate(zip(before, after, strict=True), 1):
            if (
                s["step"] != i * 8
                or d["step"] != s["step"]
                or d["ticks"] != s["ticks"]
                or s["idle_xyz"] != d["control_xyz"]
                or s["idle_mm"] != d["control_mm"]
            ):
                raise ValueError("Mismatched drift comparison")
        tests[path.stem] = {
            "anticipated": direct["trigger"],
            "seed": direct["seed"],
            "seconds": [round(s["ticks"] * snap["timestep"], 6) for s in before],
            "snapshot_mm": [s["idle_mm"] for s in before],
            "direct_mm": [s["idle_mm"] for s in after],
        }
    if len(tests) != 20:
        raise ValueError("Missing matched idle controls")
    return tests


def evidence(path, u, scene):
    with np.load(path.with_suffix(".npz")) as f:
        d = dict(f)
    n = (len(u) + 7) // 8
    if (
        d["q"].shape != (n, 14)
        or d["aperture"].shape != (n, 2)
        or len(d["dz"]) != len(u)
        or d["head"].shape != (2, 240, 320, 3)
        or sha(d["q"][0]) != scene["initial"]["q"]
        or any(not np.isfinite(a).all() for a in d.values())
    ):
        raise ValueError(f"Incomplete trajectory: {path}")
    return d


def verify(trials, data, cmd, scene, cfg, bias, signature):
    a, b = (trials[t] for t in MODES)
    x, y = (data[t] for t in MODES)
    u, v = (cmd[t] for t in MODES)
    compare(a, b)
    if (
        a["applied"]
        or a["signature"] != RELEASE
        or b["signature"] != manifest_hash(cfg)
        or any(
            r["opening"] != "direct"
            or r["interventions"]
            or any(e["retry"] for e in r["events"])
            for r in (a, b)
        )
    ):
        raise ValueError("Unexpected policy")
    anchor = b["anchor"]
    proposal = y["proposal"]
    first = y["first"]
    event = b["events"][0]
    if (
        anchor["signature"] != signature
        or anchor["caption"] != digest(scene["instruction"].encode())
        or anchor["rgb"] != scene["rgb"]
        or anchor["q"] != scene["initial"]["q"]
        or sha(proposal) != anchor["proposal"]
        or proposal.shape != (96, 14)
        or not np.array_equal(x["head"][0], y["head"][0])
        or not np.array_equal(x["aperture"][0], y["aperture"][0])
        or event["candidate"] != sha(first)
        or not np.array_equal(u[:24], first)
    ):
        raise ValueError("Different calibration inputs or first model proposal")
    apply = eligible(first, anchor["support"], cfg)
    if (
        apply != b["applied"]
        or event["apply"] != apply
        or not np.array_equal(v[:24], center(first, bias) if apply else first)
    ):
        raise ValueError("Changed policy decision")
    if not apply and any(
        not np.array_equal(x[k], y[k]) for k in ("head", "q", "dz", "aperture")
    ):
        raise ValueError("Unchanged command path did not reproduce the same physics")
    # Recompute the old decision after execution. It has no access to control in this trial.
    motion, action = decide(*x["head"], proposal)
    return {
        "apply": int(apply),
        "support": round(anchor["support"], 7),
        "inferred": anchor["inferred"],
        "motion_trigger": int(action is not None),
        "motion_mm": round(float(1000 * np.linalg.norm(motion["shift"])), 3)
        if motion is not None
        else None,
    }


def audit(root, base, job, settings, hands):
    cfg, bias, signature, records = settings
    stem = f"{job['task']}-{job['start']}"
    ref, demo, target = references(location(base, job) / "scene.json", hands)
    if (
        any(ref[k] != v for k, v in job.items())
        or not ref["expert_success"]
        or ref["seed"] != ref["start"] + len(ref["rejected"])
    ):
        raise ValueError("Changed start list")
    direct = read(root / "eval/release" / (stem + ".json"))
    if any(direct["initial"][k] != ref["initial"][k] for k in ("q", "poses", "camera")):
        raise ValueError(
            "Different initial joint target, object poses or camera matrices"
        )
    scene = dict(ref, rgb=direct["rgb"], initial=direct["initial"])
    trials, data, cmd = {}, {}, {}
    for key in MODES:
        row, u = check(root, scene, key, handoff=0)
        check_episode(row, u, scene, key)
        trials[key], cmd[key] = row, u
        data[key] = evidence(root / "eval" / key / stem, u, scene)
    decision = verify(trials, data, cmd, scene, cfg, bias, signature)
    old = base / "eval/release" / (stem + ".json")
    if not old.exists():
        old = base / "eval/follow" / old.name
    original = read(old)
    v = np.load(old.with_suffix(".npy"))
    check_episode(original, v, ref, original["tag"])
    if original["interventions"]:
        raise ValueError("No unmodified snapshot baseline")
    entry = dict(
        task=scene["task"],
        start=scene["start"],
        seed=scene["seed"],
        rgb=scene["rgb"],
        snapshot_rgb=ref["rgb"],
        physics_equal=int(scene["initial"] == ref["initial"]),
        snapshot_first_equal=int(np.array_equal(v[:24], cmd["release"][:24])),
        snapshot=int(original["success"]),
        **decision,
        old_choice=int(records[stem]["apply"]) if stem in records else None,
    )
    for k in MODES:
        entry.update(
            {
                k: int(trials[k]["success"]),
                k + "_steps": len(cmd[k]),
                k + "_actions": sha(cmd[k]),
            }
        )
        entry.update(
            {k + "_" + key: v for key, v in errors(hands, cmd[k], demo, target).items()}
        )
    clips = {
        k: {"success": r["success"], "steps": r["steps"], "clip": f"native-{k}--{stem}"}
        for k, r in trials.items()
    }
    view = {
        "task": scene["task"],
        "start": scene["start"],
        "seed": scene["seed"],
        "prompt": scene["instruction"],
        "applied": bool(decision["apply"]),
        "inferred": decision["inferred"],
        "clips": clips,
    }
    return entry, view


def metrics(records, n):
    rows = sorted(records, key=lambda r: (r["task"], r["start"]))
    groups = []
    if len(rows) != 50 * n or len({(r["task"], r["seed"]) for r in rows}) != 50 * n:
        raise ValueError("Missing or duplicate starts")
    for i in range(0, len(rows), n):
        block = rows[i : i + n]
        group = frozenset(r["rgb"] for r in block)
        if len({r["task"] for r in block}) != 1 or len(group) != n:
            raise ValueError("Unpaired task group")
        groups.append(group)
    hit = {
        k: np.array([r[k] for r in rows], bool).reshape(-1, n)
        for k in (*MODES, "snapshot")
    }
    metrics = {
        k: dict(
            success=int(hit[k].sum()),
            **summary(
                [
                    {
                        key: r[k + "_" + key]
                        for key in ("hand_cm", "hand24_cm", "joint_mae")
                    }
                    for r in rows
                ]
            ),
        )
        for k in MODES
    }
    unique = {r["rgb"]: r for r in reversed(rows)}
    change = hit["calibrated"].sum(1) - hit["release"].sum(1)
    return {
        "starts": len(rows),
        "rollouts": 2 * len(rows),
        "tasks": len(groups),
        "unique_views": len(unique),
        "matched_intent": sum(d["inferred"] == d["task"] for d in rows),
        "corrected": sum(d["apply"] for d in rows),
        "metrics": metrics,
        "paired": paired(hit["calibrated"], hit["release"], groups),
        "tasks_improved": int((change > 0).sum()),
        "tasks_worse": int((change < 0).sum()),
        "one_per_rgb": {k: sum(r[k] for r in unique.values()) for k in MODES},
        "shadow_motion": sum(d["motion_trigger"] for d in rows),
        "snapshot_comparison": dict(
            snapshot_success=int(hit["snapshot"].sum()),
            same_initial_hashes=sum(r["physics_equal"] for r in rows),
            same_pixels=sum(r["rgb"] == r["snapshot_rgb"] for r in rows),
            same_first_chunk=sum(r["snapshot_first_equal"] for r in rows),
            n_old_choices=sum(r["old_choice"] is not None for r in rows),
            changed_choices=sum(
                r["old_choice"] is not None and r["apply"] != r["old_choice"]
                for r in rows
            ),
            **paired(hit["release"], hit["snapshot"], groups),
        ),
    }


def inputs():
    folder = Path("runs/centering")
    gate = read(folder / "gate.json")
    cfg, bias = parameters(folder)
    signature = read(Path("runs/pursuit/report.json"))["online"]["signature"]
    return cfg, bias, signature, gate["records"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/native"))
    p.add_argument(
        "--verify-only",
        action="store_true",
        help="Audit every completed pair without publishing partial results.",
    )
    args = p.parse_args()
    cv2.setNumThreads(1)
    root = args.root
    tasks = read(Path("cache/rt50/index.json"))["tasks"]
    jobs = starts(tasks)
    hands = Hands()
    cfg = inputs()
    records, view = [], []
    controls = stationary(Path("runs/field"))
    for base, job in jobs:
        if (
            args.verify_only
            and not (
                root / "eval/calibrated" / f"{job['task']}-{job['start']}.json"
            ).exists()
        ):
            continue
        case, clips = audit(root, base, job, cfg, hands)
        records.append(case)
        view.append(clips)
    if args.verify_only:
        print(
            "Verified", len(records), "pairs and", len(controls), "stationary controls"
        )
        return
    results = {
        name: metrics([r for r in records if first <= r["start"] < first + 100 * n], n)
        for name, first, n in SPLITS
    }
    output = {
        "format": "sgr-native-1",
        "opening": "direct",
        "base": RELEASE,
        "anchor": cfg[2],
        "gate": cfg[0],
        "stationary": controls,
        "cohorts": results,
        "combined": metrics(records, 16),
    }
    print(output["combined"], flush=True)
    save(root / "report.json", output)
    with (root / "episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    dashboard = root / "dashboard"
    dashboard.mkdir(exist_ok=True)
    save(
        dashboard / "choice.json",
        {
            "format": "sgr-choice-1",
            "opening": "direct",
            "signature": manifest_hash(output),
            "records": view,
        },
    )


if __name__ == "__main__":
    main()
