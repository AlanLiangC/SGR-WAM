"""Summarize native cross-replays, same-scene alternative policies and paired controls."""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from .evaluate import DEV, read, sha

STARTS = [1270000 + 100 * i for i in range(4)]


def load_outcomes(root, source, scenes):
    clean, active, dev, names = [], [], [], []
    for group, task, s in scenes.tolist():
        start = int(s)
        scene = read(
            source
            / "scenes"
            / ("clean" if group == "cross" else "dev")
            / task
            / s
            / "scene.json"
        )
        if group == "dev":
            choices = []
            for tag in DEV:
                f = source / "eval" / tag / "dev/normal" / f"{task}-{s}.json"
                trial = read(f)
                if any(
                    trial[k] != scene[k]
                    for k in ("seed", "rgb", "initial", "instruction", "task")
                ):
                    raise ValueError("Unpaired policy runs")
                choices.append(trial["success"])
            dev.append(choices)
            continue
        if start != STARTS[len(clean) % 4] or (len(clean) % 4 and names[-1] != task):
            raise ValueError("Unexpected pairing")
        row = []
        for c in STARTS:
            result = read(root / "cross" / task / s / f"{c}.json")
            f = source / "eval/release/clean/normal" / f"{task}-{c}.npy"
            cmd = np.load(f)
            if (
                result["action"],
                result["rgb"],
                result["q"],
                result["seed"],
                result["candidate"],
            ) != (sha(cmd), scene["rgb"], scene["initial"]["q"], scene["seed"], c):
                raise ValueError("Replay identity changed")
            if c == start:
                trial = read(f.with_suffix(".json"))
                if any(
                    result[k] != trial[k]
                    for k in ("success", "steps", "task", "start", "rgb")
                ):
                    raise ValueError("Diagonal did not reproduce")
                movement = np.abs(cmd[:48].reshape(-1, 2, 7)[:, :, :6]).max((0, 2))
                active.append(int(movement[0] > 0.15) + 2 * int(movement[1] > 0.15))
            row.append(result["success"])
        names.append(task)
        clean.append(row)
    if len(set(names)) != 50 or len(dev) != 76 or len(clean) != 200:
        raise ValueError("Incomplete study")
    return (
        np.array(clean, bool).reshape(-1, 4, 4),
        np.array(active).reshape(-1, 4),
        np.array(dev, bool),
        names[::4],
    )


def reversals(y, arm):
    """All layout pairs. Hold the two traces fixed and require opposite native winners."""
    cases = []
    for task, mat in enumerate(y):
        for i, j in combinations(range(4), 2):
            first = mat[i, i], mat[i, j]
            second = mat[j, i], mat[j, j]
            if first[0] != first[1] and second == first[::-1]:
                cases.append(
                    (
                        task,
                        i,
                        j,
                        i if first[0] else j,
                        j if first[0] else i,
                        int(arm[task, i] == arm[task, j]),
                    )
                )
    return cases


def rank_cases(cases, scores):
    one, both, total, ties = 0, 0, 0, 0
    for task, i, j, w, v, _ in cases:
        a = scores[task, i, w] - scores[task, i, v]
        b = scores[task, j, v] - scores[task, j, w]
        ties += int(a == 0) + int(b == 0)
        one += int(a > 0) + int(b > 0)
        both += int(a > 0 and b > 0)
        total += 1
    return {"pairs": total, "rows_correct": one, "both": both, "ties": ties}


def choose(y, scores):
    return np.take_along_axis(y, scores.argmax(-1)[..., None], axis=-1)[..., 0]


def counts(a, b):
    return {"wins": int((a & ~b).sum()), "losses": int((~a & b).sum())}


def paired(a, b, groups):
    # Resample tasks, tying any instructions with identical sets of initial views.
    clusters = {}
    for k, diff in zip(groups, a.astype(int) - b.astype(int), strict=True):
        prev, n = clusters.get(k, (0, 0))
        clusters[k] = (prev + diff.sum(), n + len(diff))
    x = np.array(list(clusters.values()))
    ix = np.random.default_rng(1901).integers(len(x), size=(20000, len(x)))
    draws = x[ix].sum(1)
    ci = np.quantile(100 * draws[:, 0] / draws[:, 1], [0.025, 0.975])
    return dict(
        **counts(a, b),
        points=round(100 * (a.mean() - b.mean()), 2),
        interval=np.round(ci, 2).tolist(),
        clusters=len(x),
    )


def evaluate(y, dev, scores, cases):
    cross = scores[: y.shape[0] * 4].reshape(y.shape)
    same = scores[y.shape[0] * 4 :, : len(DEV)]
    success = choose(y, cross)
    # All three wrong initial views per row, with identical text and joints.
    swapped = sum(int(choose(y, np.roll(cross, i, axis=1)).sum()) for i in (1, 2, 3))
    same_pick = choose(dev, same)
    base = dev[:, 0]
    detail = {}
    for i, name in enumerate(DEV[1:], 1):
        changed = dev[:, 0] != dev[:, i]
        selected = choose(dev[:, [0, i]], same[:, [0, i]])
        detail[name] = dict(
            decisive=int(changed.sum()),
            correct=int(selected[changed].sum()),
            **counts(selected, base),
        )
    return {
        "success": int(success.sum()),
        "vs_source": counts(success, y.diagonal(axis1=1, axis2=2)),
        "swapped": swapped,
        "source": int((cross.argmax(-1) == np.arange(4)).sum()),
        "tied": int(((cross == cross.max(-1, keepdims=True)).sum(-1) > 1).sum()),
        "reversal": rank_cases(cases, cross),
        "same_arm": rank_cases([c for c in cases if c[-1]], cross),
        "dev": dict(
            success=int(same_pick.sum()), **counts(same_pick, base), pairs=detail
        ),
    }, success


def training(root):
    result = {}
    for folder, selection in ((root, "mse"), (root / "retrieval", "retrieval")):
        for f in sorted(folder.glob("models/*/done.json")):
            m = read(f)
            h = m["history"]
            r = h[m["selected"] - 1]
            result[f"{selection}/{m['variant']}/{m['seed']}"] = {
                "selected": r["epoch"],
                "epochs": len(h),
                "params": m["params"],
                "mse": round(r["mse"], 5),
                "nearest": round(r["nearest"] * m["validation_episodes"]),
                "match": round(r["match"] * m["validation_episodes"])
                if r["match"] is not None
                else None,
                "active_min": min(z["active_fraction"] for z in h),
            }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/binding"))
    p.add_argument("--source", type=Path, default=Path("runs/generalization"))
    args = p.parse_args()
    root = args.root
    with np.load(root / "scores.npz") as file:
        scores = dict(file)
    scenes = scores.pop("scenes")
    y, arm, dev, tasks = load_outcomes(root, args.source, scenes)
    cases = reversals(y, arm)
    diag = y.diagonal(axis1=1, axis2=2)
    primary = "retrieval/match"
    study = {
        "tasks": len(y),
        "layouts": int(diag.size),
        "cells": int(y.size),
        "diagonal": int(diag.sum()),
        "cross_only": int(y.sum() - diag.sum()),
        "oracle": int(y.any(2).sum()),
        "available_rescues": int((~diag & y.any(2)).sum()),
        "one_trace_per_task": int(y.sum(1).max(-1).sum()),
        "random_expected": y.sum().item() / 4,
        "dev": {
            **dict(zip(DEV, dev.sum(0).tolist(), strict=True)),
            "oracle": int(dev.any(1).sum()),
            "decisive": int((dev.any(1) != dev.all(1)).sum()),
        },
    }
    results, chosen = {}, {}
    for key, matrix in scores.items():
        results[key], chosen[key] = evaluate(y, dev, matrix, cases)
    groups = [
        frozenset(
            read(args.source / "scenes/clean" / task / str(start) / "scene.json")["rgb"]
            for start in STARTS
        )
        for task in tasks
    ]
    contrast = {
        key: paired(chosen[primary], value, groups)
        for key, value in chosen.items()
        if key != primary and key.count("/") == 1
    }
    out = {
        "format": "sgr-binding-1",
        "study": study,
        "primary": primary,
        "results": results,
        "paired": contrast,
        "training": training(root),
    }
    (root / "report.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    with (root / "choices.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        keys = [k for k in scores if k.count("/") == 1]
        writer.writerow(
            ["task", "start", "candidate", "active_arms", "native_success", *keys]
        )
        for r, (_, t, s) in enumerate(scenes[:200]):
            for c, id_ in enumerate(STARTS):
                writer.writerow(
                    [
                        t,
                        s,
                        id_,
                        arm[r // 4, c],
                        int(y[r // 4, r % 4, c]),
                        *[float(scores[k][r, c]) for k in keys],
                    ]
                )
    print(study)
    for key, r in results.items():
        if key.count("/") == 1:
            print(key, r["success"], r["reversal"], r["same_arm"], r["dev"]["success"])
    print(contrast)


if __name__ == "__main__":
    main()
