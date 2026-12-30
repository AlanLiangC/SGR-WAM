"""Audit every changed path and publish paired direct-start outcomes for four policies."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from ..feedback import manifest_hash
from ..feedback.completion import WINDOW, Completion, choose
from ..feedback.deployment import manifest
from ..feedback.finish import SOURCES, forks, original
from ..feedback.native import SPLITS, starts
from ..robotwin.scene import save
from .evaluate import read, sha
from .field_report import check_episode
from .native_report import audit, evidence, inputs
from .outcomes import Hands, check
from .report import paired

TAGS = ("release", "calibrated", "retry", "full")
PAIRS = [
    ("full", "release"),
    ("calibrated", "release"),
    ("retry", "release"),
    ("full", "calibrated"),
    ("full", "retry"),
]


def exact(difference, groups):
    """Two-sided paired sign flip, one sign per group of tasks with shared starts."""
    effects = Counter()
    for group, delta in zip(groups, difference, strict=True):
        effects[group] += int(delta.sum())
    observed = abs(sum(effects.values()))
    sums = Counter({0: 1})
    for change in effects.values():
        if change:
            updated = Counter()
            for value, count in sums.items():
                updated[value + change] += count
                updated[value - change] += count
            sums = updated
    return sum(v for k, v in sums.items() if abs(k) >= observed) / sum(sums.values())


def summary(rows, n):
    rows = sorted(rows, key=lambda r: (r["task"], r["start"]))
    if len(rows) != 50 * n or len({(r["task"], r["seed"]) for r in rows}) != 50 * n:
        raise ValueError("Unpaired starts")
    groups = [
        frozenset(r["rgb"] for r in rows[k : k + n]) for k in range(0, len(rows), n)
    ]
    if any(len(g) != n for g in groups):
        raise ValueError("Duplicate start within a task")
    task = [r["task"] for r in rows[::n]]
    hit = {k: np.asarray([r[k] for r in rows], bool).reshape(50, n) for k in TAGS}
    unique = list({r["rgb"]: r for r in reversed(rows)}.values())
    by_task = {
        key: {k: int(hit[k][i].sum()) for k in TAGS} for i, key in enumerate(task)
    }
    comparisons = {}
    for a, b in PAIRS:
        diff = hit[a].astype(int) - hit[b].astype(int)
        per = diff.sum(1)
        comparisons[a + "_vs_" + b] = dict(
            **paired(hit[a], hit[b], groups),
            exact_p=round(exact(diff, groups), 7),
            tasks_improved=int((per > 0).sum()),
            tasks_worse=int((per < 0).sum()),
            largest_task_gain=int(per.max()),
            net_without_largest=int(per.sum() - per.max()),
        )
    triggered = {}
    for k, tag in SOURCES.items():
        cases = [r for r in rows if r[k + "_at"] is not None]
        counts = {}
        for mode in ("continuation", "reacquire", "all"):
            use = [d for d in cases if mode == "all" or d[k + "_mode"] == mode]
            counts[mode] = {
                "n": len(use),
                "wins": sum(d[k] > d[tag] for d in use),
                "losses": sum(d[k] < d[tag] for d in use),
                "successes": sum(d[k] for d in use),
                "base": sum(d[tag] for d in use),
                "finished_during": sum(
                    d[k] and d[k + "_steps"] <= d[k + "_at"] + WINDOW for d in use
                ),
            }
        triggered[k] = counts
    return {
        "n": len(rows),
        "corrected": sum(r["apply"] for r in rows),
        "success": {k: int(h.sum()) for k, h in hit.items()},
        "unique_views": len(unique),
        "one_per_rgb": {k: sum(r[k] for r in unique) for k in TAGS},
        "comparisons": comparisons,
        "interventions": triggered,
        "per_task": by_task,
        "new_rollouts": sum(r[k + "_source"] == k for k in SOURCES for r in rows),
    }


def verified_fork(root, base, stem, tag, prior, decision, bank, bias, signature, at):
    orig = prior[SOURCES[tag]]
    row, u = check(root, orig, tag, handoff=0)
    check_episode(row, u, orig, tag)
    state = evidence(root / "eval" / tag / stem, u, row)
    if (
        row["signature"] != signature
        or row["opening"] != "direct"
        or row["anchor"] != prior["calibrated"]["anchor"]
        or row["applied"] != orig["applied"]
        or row["at"] != at
        or row["interventions"] != 1
        or not np.array_equal(u[:at], orig["u"][:at])
        or not np.array_equal(state["first"], prior["release"]["u"][:24])
        or row["anchor"]["proposal"] != sha(state["proposal"])
    ):
        raise ValueError(f"Changed pre-intervention trajectory {stem}")
    with np.load(base / "eval" / SOURCES[tag] / (stem + ".npz")) as old:
        for key, n in [
            ("q", at // 8 + 1),
            ("dz", at),
            ("aperture", at // 8 + 1),
            ("head", 2),
        ]:
            if not np.array_equal(old[key][:n], state[key][:n]):
                raise ValueError("Unmatched pre-intervention measurements")
    kind, plan = choose(bank, decision["inferred"], u[:at], bias)
    e = row["events"]
    if (
        not np.array_equal(plan, state["repair"])
        or not np.array_equal(plan[: len(u) - at], u[at : at + WINDOW])
        or row["repair"] != kind
        or e[0]["after"] != bank.due[decision["inferred"]]
        or e[at // 8]["plan"] != sha(plan)
        or [v["step"] for v in e if v["retry"]] != [at]
        or any(
            v.get("repair") != (kind if at <= v["step"] < at + WINDOW else None)
            for v in e
        )
    ):
        raise ValueError("Changed recovery choice or duration")
    return row


def evaluate(root, base, bank, settings, master, jobs):
    hands = Hands()
    signature = manifest_hash(master)
    rows, archive = [], []
    for source, job in jobs:
        meta, clips = audit(base, source, job, settings, hands)
        stem = f"{job['task']}-{job['start']}"
        cases = original(base, stem)
        plan = forks(cases, bank)
        for tag in SOURCES:
            path, at = plan[tag]
            if path == tag:
                trial = verified_fork(
                    root, base, stem, tag, cases, meta, bank, settings[1], signature, at
                )
                cases[tag] = trial
                clips["clips"][tag] = {
                    "success": trial["success"],
                    "steps": trial["steps"],
                    "clip": f"completion-{tag}--{stem}",
                    "resets": [at],
                    "repair": trial["repair"],
                }
            else:
                if (root / "eval" / tag / (stem + ".json")).exists():
                    raise ValueError("Extraneous branch")
                cases[tag] = cases[path]
                clips["clips"][tag] = clips["clips"][path]
            r = cases[tag]
            meta.update(
                {
                    tag: int(r["success"]),
                    tag + "_steps": r["steps"],
                    tag + "_at": at,
                    tag + "_mode": r.get("repair"),
                    tag + "_actions": r["commands"],
                    tag + "_source": path,
                }
            )
        rows.append(meta)
        archive.append(clips)
    return rows, archive


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/completion"))
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    root = args.root
    base = Path("runs/native")
    master = read(root / "policy.json")
    if master != manifest(Path.cwd()):
        raise ValueError("Changed model")
    jobs = starts(master["tasks"])
    settings = inputs()
    bank = Completion()
    if args.verify_only:
        subset = []
        for src, job in jobs:
            stem = f"{job['task']}-{job['start']}"
            if (base / "eval/calibrated" / (stem + ".json")).is_file():
                needs = forks(original(base, stem), bank)
                if all(
                    k != tag or (root / "eval" / tag / (stem + ".json")).is_file()
                    for k, (tag, _) in needs.items()
                ):
                    subset.append((src, job))
        rows, _ = evaluate(root, base, bank, settings, master, subset)
        print(
            "Audited",
            len(rows),
            "starts including",
            sum(d["full_at"] is not None for d in rows),
            "full forks",
        )
        return
    rows, archive = evaluate(root, base, bank, settings, master, jobs)
    group = {
        k: summary([d for d in rows if first <= d["start"] < first + 100 * n], n)
        for k, first, n in SPLITS
    }
    output = {
        "format": "sgr-completion-results-1",
        "opening": "direct",
        "primary": "pursuit/full_vs_release",
        "policy": manifest_hash(master),
        "cohorts": group,
        "combined": summary(rows, 16),
    }
    for key, stats in [*group.items(), ("combined", output["combined"])]:
        print(
            key,
            stats["success"],
            stats["comparisons"]["full_vs_release"],
            stats["interventions"]["full"],
            flush=True,
        )
    save(root / "report.json", output)
    with (root / "episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    dest = root / "dashboard"
    dest.mkdir(exist_ok=True)
    save(
        dest / "choice.json",
        {
            "format": "sgr-choice-1",
            "opening": "direct",
            "signature": manifest_hash(output),
            "records": archive,
        },
    )


if __name__ == "__main__":
    main()
