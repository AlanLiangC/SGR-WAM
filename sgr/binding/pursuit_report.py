"""Audit causal observations, identical pre-intervention physics and native stop rules."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from ..feedback import RELEASE, manifest_hash
from ..feedback.branch import cohort
from ..feedback.field import load_anchor
from ..feedback.intercept import decide, intercept
from ..feedback.reliability import approve, train
from ..feedback.tracking import FIRST, ROUNDS, fixed_reachable
from ..robotwin.scene import save
from ..robotwin.scene import sha as digest
from .evaluate import read, sha
from .field_report import check_episode
from .outcomes import check
from .report import paired


def validate_change(trial, u, info, proposal, now, mode, plan):
    event = trial["events"][1]
    change = plan if mode == "follow" else intercept(proposal, info, 0.0, lift_steps=12)
    if (
        trial["interventions"] != 1
        or not event["retry"]
        or event["motion"] != info
        or event["current"] != sha(now)
        or event["action"] != sha(change)
        or not np.array_equal(u[8:24], change[: len(u) - 8])
    ):
        raise ValueError("Control did not follow the recorded decision")


def matching(a, b):
    for k, n in [("q", 2), ("dz", 8)]:
        if not np.array_equal(a[k][:n], b[k][:n]):
            raise ValueError("Physical fork mismatch")


def result(scene, record, info, trials):
    out = {
        "task": scene["task"],
        "start": scene["start"],
        "seed": scene["seed"],
        "rgb": scene["rgb"],
        "inferred": record["inferred"],
        "trigger": int(info is not None),
        "motion_mm": round(float(1000 * np.linalg.norm(info["shift"])), 2)
        if info
        else None,
        "points": info["points"] if info else None,
        "inliers": info["inliers"] if info else None,
        "gain": info["gain"] if info else None,
        "arm": info["arm"] if info else None,
    }
    for name, trial in trials.items():
        out[name] = int(trial["success"])
        out[name + "_steps"] = trial["steps"]
        out[name + "_actions"] = trial["commands"]
    return out


def summary(rows, n):
    if len(rows) != 50 * n or len({(d["task"], d["start"]) for d in rows}) != len(rows):
        raise ValueError("Wrong cohort")
    rows = sorted(rows, key=lambda d: (d["task"], d["start"]))
    groups = [
        frozenset(x["rgb"] for x in rows[i : i + n]) for i in range(0, len(rows), n)
    ]
    if any(len(g) != n for g in groups):
        raise ValueError("Repeated view within a task")
    hit = {
        k: np.array([r[k] for r in rows], bool).reshape(-1, n)
        for k in ("release", "fixed", "follow")
    }
    fired = [r for r in rows if r["trigger"]]
    triggers = {
        k: [r for r in fired if r["task"] == k]
        for k in sorted({x["task"] for x in fired})
    }
    changes = {
        k: paired(hit["follow"], v, groups) for k, v in hit.items() if k != "follow"
    }
    coverage = {
        k: dict(triggered=len(v), **{name: sum(r[name] for r in v) for name in hit})
        for k, v in triggers.items()
    }
    return {
        "layouts": len(rows),
        "unique_views": len({r["rgb"] for r in rows}),
        "inferred": sum(r["task"] == r["inferred"] for r in rows),
        "corrected": len(fired),
        "corrected_views": len({r["rgb"] for r in fired}),
        "by_task": coverage,
        "success": {k: int(v.sum()) for k, v in hit.items()},
        "comparisons": changes,
    }


def historical(root, dev):
    folder = root / ("dev_flow" if dev else "flow")
    paths = sorted(folder.glob("*.json"))
    if len(paths) != (500 if dev else 200):
        raise ValueError("Finish the complete motion check")
    logs = {r["stem"]: Path(r["ref"]) for r in read(root / "development.json")}
    rows = []
    for file in paths:
        f = read(file)
        a, proposal = load_anchor(root, file.stem, dev)
        source = logs[file.stem] if dev else root / "eval/release" / file.name
        original = read(source)
        prior = np.load(source.with_suffix(".npy"))
        if (
            sha(prior) != original["commands"]
            or sha(prior[:8]) != f["prefix"]
            or f["rgb"] != original["rgb"]
            or original["weights"] != RELEASE
            or original["pulse"]
            or original["delay"]
            or a["rgb"] != f["rgb"]
            or digest(original["instruction"].encode()) != a["caption"]
        ):
            raise ValueError("Different earlier input")
        info = plan = None
        times = np.where(proposal[:, 6::7] < 0.25)[0]
        if len(times) and times[0] >= 32 and len(prior) >= 8:
            with np.load(file.with_suffix(".npz")) as data:
                now = data["now"]
                info, plan = decide(data["first"], now, proposal)
            if sha(now) != f["current"]:
                raise ValueError("Changed second frame")
        if (
            info != f["info"]
            or (sha(plan) if plan is not None else None) != f["action"]
        ):
            raise ValueError("Changed motion decision")
        trials = {"release": original}
        for mode in ("follow", "fixed"):
            if plan is None:
                trials[mode] = original
                continue
            location = root / ("dev" if dev else "eval") / mode / file.name
            trial = read(location)
            cmd = np.load(location.with_suffix(".npy"))
            check_episode(trial, cmd, original, mode)
            if (
                not np.array_equal(prior[:8], cmd[:8])
                or location.with_suffix(".mp4").stat().st_size < 1000
            ):
                raise ValueError("Invalid fork")
            with (
                np.load(location.with_suffix(".npz")) as x,
                np.load(source.with_suffix(".npz")) as y,
            ):
                matching(x, y)
            validate_change(trial, cmd, info, proposal, now, mode, plan)
            trials[mode] = trial
        rows.append(result(original, a, info if plan is not None else None, trials))
    return rows


def online(root, support):
    tasks = read(Path("cache/rt50/index.json"))["tasks"]
    jobs = sorted(cohort(tasks, FIRST, ROUNDS), key=lambda d: (d["task"], d["start"]))
    rows, records = [], []
    signatures = set()
    prior = set()
    for study in ("feedback", "generalization", "generation", "branch", "field"):
        for path in (Path("runs") / study / "scenes").glob("*/*/*/scene.json"):
            s = read(path)
            prior.add((s["task"], s["rgb"]))
    repeats = 0
    for job in jobs:
        task, start = job["task"], job["start"]
        stem = f"{task}-{start}"
        path = root / "scenes/branch" / task / str(start)
        scene = read(path / "scene.json")
        if (
            any(scene[k] != v for k, v in job.items())
            or not scene["expert_success"]
            or (task, scene["rgb"]) in prior
            or scene["seed"] != scene["start"] + len(scene["rejected"])
        ):
            raise ValueError("Different or repeated start")
        first = np.load(path / "rgb.npy")
        base = root / "eval/follow" / stem
        trial, u = check(root, scene, "follow", handoff=0)
        check_episode(trial, u, scene, "follow")
        a = trial["anchor"]
        signatures.add(a["signature"])
        with np.load(base.with_suffix(".npz")) as d:
            x = dict(d)
        proposal = x["anchor"]
        if (
            a["caption"] != digest(scene["instruction"].encode())
            or a["q"] != scene["initial"]["q"]
            or sha(first) != a["rgb"]
            or a["rgb"] != scene["rgb"]
            or sha(proposal) != a["proposal"]
            or proposal.shape != (96, 14)
            or not np.isfinite(proposal).all()
            or not np.array_equal(first[0], x["head"][0])
            or x["head"].shape != (2, 240, 320, 3)
        ):
            raise ValueError("Wrong initial inputs")
        info, plan = decide(*x["head"], proposal)
        changed = plan is not None
        trials = {"follow": trial}
        if changed:
            validate_change(trial, u, info, proposal, x["head"][1], "follow", plan)
        elif trial["interventions"] or "correction" in x:
            raise ValueError("Undeclared correction")
        fallback = changed and not fixed_reachable(proposal, info)
        for mode in ("release", "fixed"):
            src = root / "eval" / mode / stem
            if mode == "fixed" and fallback:
                if src.with_suffix(".json").exists():
                    raise ValueError("Unexpected infeasible IK trajectory")
                trials["fixed"] = trials["release"]
                continue
            if not changed and not src.with_suffix(".json").exists():
                trials[mode] = trial
                continue
            other, v = check(root, scene, mode, handoff=0)
            check_episode(other, v, scene, mode)
            with np.load(src.with_suffix(".npz")) as y:
                matching(x, y)
                if not np.array_equal(x["head"], y["head"]) or not np.array_equal(
                    u[:8], v[:8]
                ):
                    raise ValueError("Different pre-decision images or prefix")
                if mode == "fixed":
                    if not changed or not np.array_equal(y["anchor"], proposal):
                        raise ValueError("Wrong fixed arm")
                    validate_change(other, v, info, proposal, y["head"][1], mode, plan)
                elif other["interventions"]:
                    raise ValueError("Wrong release control")
                if not changed:
                    if not (
                        np.array_equal(v, u)
                        and np.array_equal(x["dz"], y["dz"])
                        and np.array_equal(x["q"], y["q"])
                        and trial["success"] == other["success"]
                    ):
                        raise ValueError("Unchanged path differs from original")
                    repeats += 1
            trials[mode] = other if changed else trial
        item = result(scene, a, info if changed else None, trials)
        item["fixed_abstained"] = int(fallback)
        item["approved"] = int(changed and approve(support, info))
        rows.append(item)
        clips = {
            k: {
                "steps": r["steps"],
                "success": r["success"],
                "resets": [e["step"] for e in r["events"] if e["retry"]],
                "clip": f"pursuit-{r['tag']}--{stem}",
            }
            for k, r in trials.items()
        }
        records.append(
            {
                "task": task,
                "start": start,
                "seed": scene["seed"],
                "prompt": scene["instruction"],
                "inferred": a["inferred"],
                "motion_mm": item["motion_mm"],
                "fixed_abstained": bool(fallback),
                "clips": clips,
            }
        )
    if len(signatures) != 1 or repeats < 1:
        raise ValueError("Missing parity controls or inconsistent weights")
    stats = summary(rows, ROUNDS)
    groups = [
        frozenset(r["rgb"] for r in rows[i : i + ROUNDS])
        for i in range(0, len(rows), ROUNDS)
    ]
    raw = np.array([r["release"] for r in rows], bool).reshape(-1, ROUNDS)
    selected = np.array(
        [r["follow"] if r["approved"] else r["release"] for r in rows], bool
    ).reshape(-1, ROUNDS)
    stats["secondary"] = dict(
        approved=sum(r["approved"] for r in rows),
        success=int(selected.sum()),
        **paired(selected, raw, groups),
    )
    skipped = sum(r["fixed_abstained"] for r in rows)
    stats.update(
        signature=signatures.pop(),
        unchanged_replays=repeats,
        fixed_abstained=skipped,
        rollouts=len(rows) + 2 * stats["corrected"] + repeats - skipped,
    )
    return stats, rows, records


def retained(root, rows):
    observations = []
    for r in rows:
        if not (r["trigger"] and r["follow"]):
            continue
        stem = f"{r['task']}-{r['start']}"
        verify = read(root / "retention" / (stem + ".json"))
        if verify["commands"] != r["follow_actions"]:
            raise ValueError("Wrong retention replay")
        test = verify["test"]
        samples = test["samples"]
        if (
            len(samples) != 5
            or abs(samples[-1]["tick"] * test["timestep"] - 2.0) > 1e-4
        ):
            raise ValueError("Wrong hold time")
        observations.append(
            {
                "stem": stem,
                "contacts": all(len(s["links"]) >= 2 for s in samples),
                "min_height_mm": min(s["mm"] for s in samples),
                "last_height_mm": samples[-1]["mm"],
                "high": test["retained"],
            }
        )
    return {
        "count": len(observations),
        "pinched": sum(r["contacts"] for r in observations),
        "high": sum(r["high"] for r in observations),
        "episodes": observations,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/pursuit"))
    p.add_argument("--field", type=Path, default=Path("runs/field"))
    p.add_argument("--previous-only", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    previous = historical(args.field, True)
    field = historical(args.field, False)
    output = {
        "format": "sgr-pursuit-1",
        "opening": "snapshot",
        "development": summary(previous, 10),
        "field": summary(field, 4),
    }
    print(output, flush=True)
    if args.previous_only:
        return
    model = read(args.root / "support.json")
    if model != train(args.field):
        raise ValueError("Secondary model is not from earlier forks")
    stats, rows, records = online(args.root, model)
    output["support"] = model
    output["retention"] = {
        "previous": retained(args.field, previous + field),
        "online": retained(args.root, rows),
    }
    output["online"] = stats
    print(stats, flush=True)
    save(args.root / "report.json", output)
    with (args.root / "episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", *rows[0]], lineterminator="\n")
        writer.writeheader()
        for key, items in [
            ("development", previous),
            ("field", field),
            ("online", rows),
        ]:
            writer.writerows(dict(split=key, **r) for r in items)
    view = args.root / "dashboard"
    view.mkdir(exist_ok=True)
    save(
        view / "choice.json",
        {
            "format": "sgr-choice-1",
            "signature": manifest_hash(stats),
            "records": records,
        },
    )


if __name__ == "__main__":
    main()
