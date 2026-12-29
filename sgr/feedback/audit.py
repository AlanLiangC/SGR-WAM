"""Audit physical starts, training labels, language reuse and the original phase control."""

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .data import fold, outcomes, verified
from .mix import subset
from .report import digest, save, sign_test
from .scenes import CONFIG, cohort, location, read


def normalize(s):
    return " ".join(s.lower().split())


def audit_videos(root):
    """Check the actual decoded streams, including the final observation after control."""
    import cv2

    def inspect(path):
        expected = (read(path)["steps"] + 7) // 8 + 1
        stream = cv2.VideoCapture(
            str(path.with_suffix(".mp4")), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1]
        )
        try:
            if not stream.isOpened() or stream.get(cv2.CAP_PROP_FPS) != 6.25:
                raise ValueError(f"Unreadable playback clock in {path}")
            if (
                stream.get(cv2.CAP_PROP_FRAME_WIDTH),
                stream.get(cv2.CAP_PROP_FRAME_HEIGHT),
            ) != (960, 480):
                raise ValueError(f"Unexpected replay dimensions in {path}")
            if not all(stream.grab() for _ in range(expected)) or stream.grab():
                raise ValueError(f"Truncated or extended playback in {path}")
        finally:
            stream.release()
        return expected

    files = [p for p in (root / "eval").glob("*/*/*/*.json") if p.parts[-3] != "train"]
    if not files:
        raise ValueError("No published clips to check")
    with ThreadPoolExecutor(8) as pool:
        return {
            "clips": len(files),
            "frames": sum(pool.map(inspect, files)),
            "fps": 6.25,
        }


def phase(root):
    rows = []
    for path in sorted((root / "diagnostic").glob("*.json")):
        old = Path("runs/rt50/eval/final/epoch-0057") / path.name
        a, b = read(old), read(path)
        for k in (
            "task",
            "seed",
            "limit",
            "instruction",
            "weights",
            "first_rgb",
            "expert_success",
        ):
            if a[k] != b[k]:
                raise ValueError("Unmatched original phase control")
        step = next((e["step"] for e in a["events"] if e["slot"] == 2), a["steps"])
        if not np.array_equal(
            np.load(old.with_suffix(".npy"))[:step],
            np.load(path.with_suffix(".npy"))[:step],
        ):
            raise ValueError("Old policy differed before pointer override")
        if any(e["slot"] == 2 for e in b["events"]):
            raise ValueError("Uncapped pointer")
        rows.append(
            {
                "task": a["task"],
                "seed": a["seed"],
                "a": a["success"],
                "b": b["success"],
                "prefix": step,
            }
        )
    if rows and len(rows) != 50:
        raise ValueError("Incomplete phase control")
    wins = sum(r["b"] and not r["a"] for r in rows)
    losses = sum(r["a"] and not r["b"] for r in rows)
    return {
        "a": sum(r["a"] for r in rows),
        "b": sum(r["b"] for r in rows),
        "wins": wins,
        "losses": losses,
        "n": len(rows),
        "p": sign_test(wins, losses),
        "rows": rows,
    }


def audit(root, cache, legacy=Path("runs/feedback")):
    general = CONFIG.stem == "generalization"
    rows = {}
    starts = defaultdict(list)
    for split in ("train", "dev", "test", "clean"):
        rows[split] = []
        for rank, job in enumerate(cohort(split)):
            if general and split == "train" and not subset("expert", rank):
                break
            path = location(root, job)
            scene = read(path / "scene.json")
            if (
                any(scene[k] != v for k, v in job.items())
                or not scene["expert_success"]
                or scene["seed"] != scene["start"] + len(scene["rejected"])
                or not scene["start"] <= scene["seed"] < scene["start"] + 80
            ):
                raise ValueError("Unexpected task/seed or unsolved reference")
            if (path / "plan.npy").exists() != (split == "train"):
                raise ValueError("Wrong demonstration split")
            with np.load(path / "initial.npz") as f:
                hashes = {k: hashlib.sha256(f[k].tobytes()).hexdigest() for k in f}
            if hashes != scene["initial"]:
                raise ValueError("Snapshot hash mismatch")
            signature = (
                hashes["physics"],
                hashes["poses"],
                hashes["camera"],
                hashes["q"],
                scene["rgb"],
            )
            starts[signature].append((split, scene["task"], scene["seed"]))
            rows[split].append(scene)
    # Static actors are outside PhysX pack(). Include fixed poses, camera and targets.
    groups_to_check = list(rows.values())
    historical = []
    if general:
        historical = [read(p) for p in (legacy / "scenes/train").glob("*/*/scene.json")]
        if not historical:
            raise ValueError("Missing V3 training scenes")
        groups_to_check.append(historical)
    previous_prompts = {normalize(x["instruction"]) for x in historical}
    for key in ("rgb", "complete" if general else "physics"):
        groups = [
            {
                r["rgb"]
                if key == "rgb"
                else tuple(sorted(r["initial"].items()))
                if key == "complete"
                else r["initial"][key]
                for r in val
            }
            for val in groups_to_check
        ]
        if len(set.union(*groups)) != sum(map(len, groups)):
            raise ValueError(f"Cross-split repeated {key}")
    texts = {k: {normalize(r["instruction"]) for r in val} for k, val in rows.items()}
    expected = set.union(*texts.values())
    seen = set()
    n = 0
    for line in (Path(os.environ["ROBOTWIN_DATA"]) / "meta/episodes.jsonl").open():
        for prompt in json.loads(line)["tasks"]:
            n += 1
            key = normalize(prompt)
            if key in expected:
                seen.add(key)
    selected = {normalize(s) for s in read(Path("cache/rt50/index.json"))["sentences"]}
    counts = {}
    for split, val in rows.items():
        counts[split] = {
            "trials": len(val),
            "distinct_rgb": len({r["rgb"] for r in val}),
            "rejected_seeds": sum(len(r["rejected"]) for r in val),
            "prompts": len(texts[split]),
            "training_prompts": sum(
                normalize(r["instruction"]) in texts["train"] for r in val
            ),
            "legacy_prompts": sum(
                normalize(r["instruction"]) in previous_prompts for r in val
            ),
            "rolling_prompts": sum(
                normalize(r["instruction"]) in selected for r in val
            ),
            "release_matches": sum(normalize(r["instruction"]) in seen for r in val),
            "release_matches_test_only": [
                [r["task"], r["start"], r["instruction"]]
                for r in val
                if split == "test" and normalize(r["instruction"]) in seen
            ],
        }
    records = {}
    sources = ("expert", "offset", "shallow") if general else ("expert", "release")
    for src in sources:
        totals, per_task = Counter(), defaultdict(Counter)
        for rank, scene in enumerate(rows["train"][: 40 if src == "release" else None]):
            if general and not subset(src, rank):
                break
            task, start = scene["task"], scene["start"]
            folder = root / "harvest" / src / task / str(start)
            row = read(folder / "control.json")
            if (
                row["source"] != ("expert" if general else src)
                or row["rgb"] != scene["rgb"]
                or row["seed"] != scene["seed"]
                or row["task"] != task
                or row["start"] != start
            ):
                raise ValueError("Invalid label provenance")
            if row.get("archive") and digest(folder / "data.npz") != row["archive"]:
                raise ValueError("Corrupt training archive")
            trials = row.get("attempts", [])
            if general and (
                row.get("pulse") is not None
                or not row["crossed"]
                or not row[
                    {"expert": "lead", "offset": "bias", "shallow": "shallow"}[src]
                ]
            ):
                raise ValueError("Incorrect perturbation")
            if any(t["teacher"] != verified(t) for t in trials):
                raise ValueError("Teacher verification failed")
            n_good = sum(verified(t) for t in trials)
            count = {
                "scenes": 1,
                "eligible": int("rejection" not in row),
                "attempts": len(trials),
                "verified": n_good,
                "scenes_with_teacher": int(n_good > 0),
                fold(start) + "_verified": n_good,
            }
            if general:
                for t in trials:
                    if "intact" not in t:
                        continue
                    y = outcomes(t).astype(np.int32)
                    gap = y[:, 1] - y[:, 0]
                    for key, value in (
                        ("crossed", 1),
                        ("ranked", np.count_nonzero(gap)),
                        ("opposite", gap[0] * gap[1] < 0),
                    ):
                        count[key] = count.get(key, 0) + int(value)
            per_task[task].update(count)
            totals.update(count)
        records[src] = {"counts": totals, "by_task": dict(per_task)}
    banks = {}
    for k in ("physical", "mixed") if general else ("contact", "choice", "replay"):
        meta = read(cache / (k + ".json"))
        if digest(cache / (k + ".safetensors")) != meta["sha256"]:
            raise ValueError("Incorrect feature bank")
        banks[k] = {"samples": meta["train_examples"], "sha256": meta["sha256"]}
    return {
        "cohorts": counts,
        "repeated_starts": [v for v in starts.values() if len(v) > 1],
        "release_prompt_rows": n,
        "harvest": records,
        "latents": banks,
        "slot_control": None if general else phase(root),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs", CONFIG.stem))
    p.add_argument("--cache", type=Path, default=Path("cache", CONFIG.stem))
    p.add_argument("--legacy", type=Path, default=Path("runs/feedback"))
    p.add_argument("--videos", action="store_true")
    a = p.parse_args()
    summary = audit(a.root, a.cache, a.legacy)
    if a.videos:
        summary["playback"] = audit_videos(a.root)
        print(summary["playback"])
    save(a.root / "audit.json", summary)
    print(summary["cohorts"])
    print({k: v["counts"] for k, v in summary["harvest"].items()})
