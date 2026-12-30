"""Summarize complete, paired direct-start evaluations. No simulator inputs are reconstructed."""

import csv
import math
from collections import Counter
from pathlib import Path

import numpy as np

from . import RECOVERY, RUN, read, write
from .deploy import publish

TAGS = {
    "release": "control",
    "rolling": "heldout",
    "common": "heldout-common",
    "guarded": "heldout-guarded",
    "no_semantic": "heldout-ablation",
    "initialized": "heldout-initial",
    "guarded_release": "heldout-prior",
}


def clustered(rows, left, right):
    """Keep repeat episodes of the same task and identical starts together."""
    groups = []
    for row in rows:
        task, image = row["task"], row["rgb"]
        cluster = [row]
        for i in range(len(groups) - 1, -1, -1):
            if any(x["task"] == task or x["rgb"] == image for x in groups[i]):
                cluster.extend(groups.pop(i))
        groups.append(cluster)
    counts = np.array(
        [
            [sum(int(r[right]) - int(r[left]) for r in group), len(group)]
            for group in groups
        ]
    )
    rng = np.random.default_rng(48219)
    draws = counts[rng.integers(len(groups), size=(20000, len(groups)))].sum(1)
    lo, hi = np.quantile(100 * draws[:, 0] / draws[:, 1], [0.025, 0.975])
    # Exact randomization distribution by integer convolution. One sign per
    # task group instead of treating the two starts as independent tasks.
    mass = Counter({0: 1})
    for d in counts[:, 0].tolist():
        updated = Counter()
        for v, n in mass.items():
            updated[v + d] += n
            updated[v - d] += n
        mass = updated
    threshold = abs(counts[:, 0].sum())
    p = sum(n for v, n in mass.items() if abs(v) >= threshold) / sum(mass.values())
    return {
        "clusters": len(groups),
        "unique_starts": len({r["rgb"] for r in rows}),
        "cluster_interval_pp": [round(float(lo), 2), round(float(hi), 2)],
        "cluster_sign_p": p,
    }


def compare(rows, left, right):
    if not rows:
        raise ValueError("Empty comparison")
    win = sum(r[right] and not r[left] for r in rows)
    lose = sum(r[left] and not r[right] for r in rows)
    discordant = win + lose
    prob = min(
        1.0,
        2
        * sum(math.comb(discordant, i) for i in range(min(win, lose) + 1))
        / 2**discordant,
    )
    return {
        "n": len(rows),
        "base": sum(x[left] for x in rows),
        "success": sum(x[right] for x in rows),
        "gains": win,
        "losses": lose,
        "delta_pp": round(100 * (win - lose) / len(rows), 3),
        "sign_p": prob,
        **(clustered(rows, left, right) if "rgb" in rows[0] else {}),
    }


def unique_first_frames(rows):
    """Sensitivity analysis fixed before testing. Use the first task in panel order."""
    by_rgb = {}
    for row in rows:
        by_rgb.setdefault(row["rgb"], row)
    return list(by_rgb.values())


def contact_trace(tag, record, weights):
    """Describe the continuously gated signal on a measured rolling rollout."""
    key = f"{record['task']}-{record['start']}"
    row = read(RUN / f"eval/{tag}/{key}.json")
    if (
        row["tag"] != tag
        or row["weights"] != weights
        or any(
            row[k] != record[k]
            for k in ("task", "seed", "start", "steps", "success", "commands", "rgb")
        )
    ):
        raise ValueError("Contact trace and verified evaluation disagree")
    values = np.asarray([event["risk"] for event in row["events"]], dtype=np.float64)
    if (
        len(values) != math.ceil(row["steps"] / 8)
        or not len(values)
        or not np.isfinite(values).all()
        or values.min() < 0
        or values.max() > 1
    ):
        raise ValueError("Invalid rolling contact signals")
    return float(values.max()), float(values.mean())


def gate_statistics(rows, mode, floor):
    peak = np.asarray([r[mode + "_peak_risk"] for r in rows])
    means = np.asarray([r[mode + "_mean_risk"] for r in rows])
    success = np.asarray([r[mode] for r in rows], dtype=bool)
    return {
        "n": len(rows),
        "peak_median": float(np.median(peak)),
        "peak_p95": float(np.quantile(peak, 0.95)),
        "mean_episode_gate": float(floor + (1 - floor) * means.mean()),
        "risk_ge_half": int((peak >= 0.5).sum()),
        "risk_ge_half_and_success": int(((peak >= 0.5) & success).sum()),
        "risk_ge_half_and_failure": int(((peak >= 0.5) & ~success).sum()),
    }


def report():
    run, done = read(RUN / "run.json"), read(RUN / "done.json")
    if done["step"] != run["plan"]["total"] or done["key"] != run["key"]:
        raise ValueError("Unfinished or mismatched job")
    trials = {k: read(RUN / "reports" / f"{v}.json") for k, v in TAGS.items()}
    if any(
        not t["verified"]
        or t["mode"] != ("rolling" if name == "initialized" else name)
        or t["panel"] != "heldout"
        or t["weights"] != done["scores"][name]["weights"]
        for name, t in trials.items()
    ):
        raise ValueError("Unaudited comparison")
    if (
        trials["no_semantic"]["step"] != trials["rolling"]["step"]
        or trials["guarded"]["step"] != trials["common"]["step"]
    ):
        raise ValueError("Ablation used different checkpoints")
    keys = ("task", "start", "seed", "rgb", "instruction", "limit", "transfer")
    reset = read(RECOVERY.with_suffix(".json"))
    supervised = set(reset["counts"]["train/retry"])
    designated = set(reset["tasks"])
    rows = []
    for group in zip(*(t["records"] for t in trials.values()), strict=True):
        base = group[0]
        if any(
            any(x[k] != base[k] for k in keys)
            or x["base_commands"] != base["commands"]
            or x["base_success"] != base["success"]
            for x in group
        ):
            raise ValueError("Different paired starts")
        record = {
            k: base[k]
            for k in ("task", "start", "seed", "rgb", "transfer", "instruction")
        }
        record["seen_retry"] = base["task"] in supervised
        if base["transfer"] == (base["task"] in designated):
            raise ValueError("Reset task split differs from training data")
        for mode, row in zip(TAGS, group, strict=True):
            record[mode] = row["success"]
            record[mode + "_steps"] = row["steps"]
            if mode in ("rolling", "initialized"):
                peak, mean = contact_trace(TAGS[mode], row, trials[mode]["weights"])
                record[mode + "_peak_risk"] = peak
                record[mode + "_mean_risk"] = mean
        record["same_commands_without_semantic"] = (
            group[list(TAGS).index("rolling")]["commands"]
            == group[list(TAGS).index("no_semantic")]["commands"]
        )
        guarded = group[list(TAGS).index("guarded")]
        record["opening_applied"] = guarded["corrected"]
        record["stall_recovery"] = guarded["interventions"]
        rows.append(record)
    if len({(r["task"], r["seed"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate evaluations")
    by_task = {
        t: {m: sum(r[m] for r in rows if r["task"] == t) for m in TAGS}
        for t in sorted({r["task"] for r in rows})
    }
    if (
        len(by_task) != 50
        or len(rows) != 50 * run["identity"]["config"]["heldout"]["count"]
    ):
        raise ValueError("Incomplete task coverage")
    groups = {
        "all": rows,
        "unique_first_frame": unique_first_frames(rows),
        "verified_retry": [r for r in rows if r["seen_retry"]],
        "other_reset": [r for r in rows if not r["transfer"] and not r["seen_retry"]],
        "no_reset": [r for r in rows if r["transfer"]],
    }
    effects = {
        k: {m: compare(seq, "release", m) for m in TAGS if m != "release"}
        for k, seq in groups.items()
    }
    effects["rolling_vs_ablation"] = compare(rows, "no_semantic", "rolling")
    effects["rolling_vs_initial"] = compare(rows, "initialized", "rolling")
    effects["guard_vs_common"] = compare(rows, "common", "guarded")
    effects["guard_vs_prior"] = compare(rows, "guarded_release", "guarded")
    effects["rolling_vs_prior"] = compare(rows, "guarded_release", "rolling")
    effects["rolling_vs_common"] = compare(rows, "common", "rolling")
    history = [read(p) for p in sorted((RUN / "validation").glob("step-*.json"))]
    if [t["step"] for t in history] != run["plan"]["eval"]:
        raise ValueError("Missing monitoring milestones")
    metrics = [read_line for read_line in metric_rows()]
    if metrics[-1]["step"] != done["step"]:
        raise ValueError("Missing last step")
    doc = {
        "format": "sgr-e2e-1",
        "run": done["key"],
        "params": run["parameters"],
        "plan": run["plan"],
        "train_seconds": done["trained"] - run["start"],
        "final_eval_seconds": done["done"] - done["trained"],
        "selected": done["selected"],
        "effects": effects,
        "tasks": by_task,
        "contact_signal": {
            m: gate_statistics(rows, m, run["identity"]["config"]["gate_floor"])
            for m in ("initialized", "rolling")
        },
        "same_commands_without_semantic": sum(
            r["same_commands_without_semantic"] for r in rows
        ),
        "lowest_reported_vram_pct": min(
            g["used_pct"] for r in metrics for g in r["memory"]
        ),
        "lowest_live_vram_pct": min(
            g["live_pct"] for r in metrics for g in r["memory"]
        ),
        "min_vram_by_gpu_pct": [
            min(r["memory"][i]["used_pct"] for r in metrics)
            for i in range(len(metrics[0]["memory"]))
        ],
        "initial_validation": read(RUN / "checks/accepted.json")["validation"],
        "monitor": [
            {
                "step": r["step"],
                "rolling": r["rolling"]["success"],
                "common": r["common"]["success"],
                "base": r["rolling"]["base"],
                "total": r["rolling"]["total"],
                "validation": r["validation"],
            }
            for r in history
        ],
    }
    dst = Path("results")
    dst.mkdir(exist_ok=True)
    tmp = dst / "e2e.csv.partial"
    with tmp.open("w", newline="") as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    tmp.replace(dst / "e2e.csv")
    write(dst / "e2e.json", doc)
    publish()
    print("Results", effects["all"], flush=True)


def metric_rows():
    import json

    with (RUN / "metrics.jsonl").open() as f:
        for line in f:
            yield json.loads(line)


if __name__ == "__main__":
    report()
