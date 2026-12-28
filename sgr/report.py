"""Build auditable results. Refuse missing or mixed-checkpoint rollouts."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def summary(run, resets):
    root = run / "full"
    policy = read(root / "policy.json")
    cfg = read(root / "settings.json")
    log = [
        json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()
    ]
    h = policy["weights_sha256"]
    if h != sha256((root / "policy.safetensors").read_bytes()).hexdigest():
        raise ValueError("Invalid deployed weights")
    samples = [cfg["initial_memory"]] + [r["memory"] for r in log]
    metrics = []
    for i in range(cfg["world"]):
        metrics.append(
            {
                "gpu": samples[0][i]["gpu"],
                "min_live_pct": min(s[i]["live_pct"] for s in samples),
                "min_used_pct": min(s[i]["used_pct"] for s in samples),
                "peak_live_mib": max(s[i]["peak_live_mib"] for s in samples),
            }
        )
    train = {
        "parameters": policy["parameters"],
        "best_step": policy["step"],
        "steps": log[-1]["step"],
        "config": policy["config"],
        "options": cfg["options"],
        "dataset": policy["training"],
        "memory": metrics,
        "median_windows_per_second": float(
            np.median([r["windows_per_second"] for r in log])
        ),
        "validation": [
            {k: v for k, v in r.items() if k != "memory"}
            for r in log
            if "selection" in r
        ],
    }
    offline = read(run / "offline.json")
    if offline.pop("weights") != h:
        raise ValueError("Inconsistent offline metrics")
    counts = defaultdict(Counter)
    sources = set()
    for p in sorted(resets.glob("*/*.json")):
        d = read(p)
        sources.add((d["task"], d["source_demo"]))
        group = counts[f"{d['task']}/seed{d['seed']}"]
        group["trials"] += 1
        group["retry"] += d["variant"].endswith("_retry")
        group["verified"] += d["teacher"]
        group["empty_continued"] += d["variant"] == "miss_continue" and d["empty"]
        group["empty_continued_lifted"] += (
            d["variant"] == "miss_continue" and d["recovered"]
        )

    def records(folder, mode):
        for f in sorted((run / folder).glob("*/*.json")):
            r = read(f)
            if (
                r["checkpoint"] != h
                or r["mode"] != mode
                or r["seed"] != 2
                or not r["events"]
            ):
                raise ValueError(f"Unexpected evidence {f}")
            yield r

    native = defaultdict(list)
    latency = []
    for row in records("native", "rollout"):
        events = row["events"]
        if (
            row["variant"] != "full"
            or row["delay"]
            or len(events) != (row["steps"] + 3) // 4
        ):
            raise ValueError("Incomplete or intervened native result")
        latency.extend(e["latency_ms"] for e in events[1:])
        native[row["task"]].append(
            {
                "layout": row["layout"],
                "steps": row["steps"],
                "score": row["score"],
                "success": row["success"],
                "final_slot": events[-1]["slot"],
            }
        )
    if set(native) != set(policy["tasks"] + policy["holdout"]) or any(
        len(v) != 3 for v in native.values()
    ):
        raise ValueError("Incomplete native evaluation")
    probe = defaultdict(dict)
    for row in records("probe", "probe"):
        if (row["task"], row["source_demo"]) in sources:
            raise ValueError("Probe leakage")
        condition, mode = row["variant"].split("_")
        key = (row["task"], row["layout"], condition)
        if mode in probe[key] or len(row["events"]) != 12:
            raise ValueError("Invalid probe")
        dz = np.array(row["dz"])
        stable = bool((dz[-3:].min(0) >= 0.03).any())
        if stable != row["stable"] or row["empty"] != (dz[0].max() < 0.01):
            raise ValueError("Physical evidence mismatch")
        # A post-hoc diagnostic distinguishes transient pickups from retention.
        picked = bool(
            (
                np.lib.stride_tricks.sliding_window_view(dz[1:], 3, axis=0).min(-1)
                >= 0.03
            ).any()
        )
        event = row["events"][0]
        probe[key][mode] = {
            "source": row["source_demo"],
            "empty": row["empty"],
            "elevated": row["elevated"],
            "stable": stable,
            "picked": picked,
            "initial_query": event["query"],
            "initial_goal": event["slot"],
            "final_goal": row["events"][-1]["slot"],
            "gate": event["gate"],
            "forecast": event["forecast"],
            "initial_lift_m": float(dz[0].max()),
            "final_sustained_lift_m": float(dz[-3:].min(0).max()),
        }
    if len(probe) != 36 or any(
        set(c) != {"full", "chunk", "ungated"} for c in probe.values()
    ):
        raise ValueError("Incomplete paired probe")
    per_task = defaultdict(Counter)
    paired = Counter()
    for (task, layout, cond), modes in probe.items():
        # Never count a failed nominal grasp as an induced miss. Compare only
        # identical interventions with verified empty preconditions for all arms.
        induced = cond in ("open", "miss")
        same_empty = induced and all(d["empty"] for d in modes.values())
        if same_empty:
            paired["attempts"] += 1
        for variant, d in modes.items():
            if same_empty:
                paired[variant] += int(d["stable"])
            stats = per_task[task + "/" + variant]
            if induced and d["empty"]:
                stats["misses"] += 1
                stats["picked"] += d["picked"]
                stats["recovered"] += d["stable"]
                stats["at_lift_goal"] += d["initial_goal"] == 1
            if not induced and d["elevated"]:
                stats["nominal_lifts"] += 1
                stats["retained"] += d["stable"]
    ablations = {}
    for mode in ("no-reset", "no-dropout"):
        folder = run / mode
        if not folder.exists():
            continue
        model = read(folder / "policy.json")
        evaluations = read(folder / "offline.json")
        records = [
            json.loads(line)
            for line in (folder / "metrics.jsonl").read_text().splitlines()
        ]
        if (
            model["weights_sha256"] != evaluations["weights"]
            or records[-1]["step"] != log[-1]["step"]
        ):
            raise ValueError(f"Incomplete ablation {mode}")
        ablations[mode] = {
            "step": model["step"],
            "validation": model["validation"],
            "offline": evaluations,
            "min_live_pct": min(v["live_pct"] for m in records for v in m["memory"]),
            "min_used_pct": min(v["used_pct"] for m in records for v in m["memory"]),
        }
    return {
        "weights": h,
        "train": train,
        "ablations": ablations,
        "reset": counts,
        "offline": offline,
        "native": native,
        "policy_latency_ms": {
            "samples": len(latency),
            "p50": float(np.median(latency)),
            "p95": float(np.percentile(latency, 95)),
        },
        "intervention": per_task,
        "paired_recovery": paired,
        "probes": {
            f"{task}/{i}/{c}": row for (task, i, c), row in sorted(probe.items())
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--resets", type=Path, default=Path("cache/resets"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = summary(args.run, args.resets)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Paired recovery", dict(report["paired_recovery"]))
    for task, rows in report["native"].items():
        print(task, sum(r["success"] for r in rows), "/", len(rows))


if __name__ == "__main__":
    main()
