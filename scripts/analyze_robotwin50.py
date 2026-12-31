"""Audit SGR-WAM's completed 50-task panel and pair it with the source run.

From SGR-WAM, source scripts/e2e_env.sh and run python scripts/analyze_robotwin50.py.
Read-only inputs. This script never starts a simulator or loads model weights.
"""

import csv
import json
import os
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np
from safetensors import safe_open
from scipy.stats import binomtest, mannwhitneyu

from sgr.e2e import CACHE, INDEX, RECOVERY, RUN, digest, read, split, write
from sgr.full import ROOT, SOURCE, SUITES, TOTAL, TRIALS, key, panel
from sgr.full.records import check

OUT = Path("results")
NOMOS = Path("../NomosWAM/runs/queue.db")
CHECKPOINT = "robotwin-wam-visual-v2-seed42-s1-0026680"
DRAWS, SEED = 50000, 42


def require(test, message):
    if not test:
        raise ValueError(message)


def reference(cases):
    """Every field of the archived start must match, including the literal prompt."""
    with closing(
        sqlite3.connect(NOMOS.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        state, n, config = db.execute(
            "SELECT state,done,config FROM jobs WHERE id=?", (SOURCE,)
        ).fetchone()
        cfg = json.loads(config)
        require(
            state == "completed"
            and n == TOTAL
            and cfg["checkpoints"] == [CHECKPOINT]
            and cfg["instruction"] == "unseen"
            and cfg["seed"] == 42,
            "Wrong reference job",
        )
        base = {}
        for (payload,) in db.execute(
            "SELECT payload FROM episodes WHERE job=?", (SOURCE,)
        ):
            r = json.loads(payload)
            k = key(r)
            require(
                k not in base
                and r["job"] == SOURCE
                and r["arm"] == "A"
                and r["replan"] == 24
                and type(r["success"]) is bool
                and 0 < r["steps"] <= r["limit"],
                f"Invalid reference {k}",
            )
            base[k] = {f: r[f] for f in (*cases[0].keys(), "success", "steps")}
    require(len(base) == TOTAL, "Incomplete reference")
    for c in cases:
        require(
            all(base[key(c)][f] == v for f, v in c.items()), f"Unpaired start {key(c)}"
        )
    return base


def instruction_audit(cases, rows):
    """Train-split demonstration and reset text. No claims about base pretraining."""
    sources = read(CACHE / "base.json")["sources"]
    for path in (INDEX, RECOVERY, RECOVERY.with_suffix(".json")):
        require(digest(path) == sources[str(path)], str(path))
    index = read(INDEX)
    train = {
        index["sentences"][j]
        for e in index["episodes"]
        if split(e) == "train"
        for j in e["text"]
    }
    prompts = {c["instruction"] for c in cases}
    extra = set()
    names = read(RECOVERY.with_suffix(".json"))["tasks"]
    with safe_open(RECOVERY, framework="numpy") as f:
        for kind in ("pair", "choice", "retry", "keep"):
            task, start = [
                f.get_tensor("train/" + kind + "/" + field)
                for field in ("task", "start")
            ]
            extra.update((names[t], int(i)) for t, i in zip(task, start, strict=True))

    def caption(pair):
        task, i = pair
        src = "generalization" if i >= 1240000 else "feedback"
        scene = read(Path("runs", src, "scenes/train", task, str(i), "scene.json"))
        require(
            scene["split"] == "train"
            and scene["task"] == task
            and scene["start"] == i
            and not scene["transfer"],
            str(pair),
        )
        return scene["instruction"]

    with ThreadPoolExecutor(8) as pool:
        train.update(pool.map(caption, sorted(extra)))

    # Some unused aliases in the original dataset are also in the unseen bank.
    # Compare against them separately, without conflating them with training inputs.
    seen = set()
    demos = {e["id"]: e for e in index["episodes"]}
    raw_matches = set()
    metadata = Path(os.environ["ROBOTWIN_DATA"]) / "meta/episodes.jsonl"
    with metadata.open() as stream:
        for line in stream:
            row = json.loads(line)
            i = row["episode_index"]
            episode = demos[i]
            labels = row["tasks"]
            require(
                i not in seen
                and episode["frames"] == row["length"]
                and all(index["sentences"][j] in labels for j in episode["text"]),
                f"Unmatched original annotations for episode {i}",
            )
            seen.add(i)
            if split(episode) == "train":
                raw_matches.update(prompts.intersection(labels))
    require(len(seen) == len(demos), "Missing source episodes")
    filtered = [
        r
        for c, r in zip(cases, rows, strict=True)
        if c["instruction"] not in raw_matches
    ]
    return dict(
        train_tasks=len({e["task"] for e in index["episodes"] if split(e) == "train"}),
        unique_test=len(prompts),
        unique_train=len(train),
        literal_overlap=len(train & prompts),
        overlapping_episodes=sum(c["instruction"] in train for c in cases),
        raw_train_annotation_overlap=len(raw_matches),
        raw_overlap_episodes=len(cases) - len(filtered),
        excluding_raw_overlap=counts(filtered),
    )


def episode(c, exported, signature):
    k = key(c)
    with np.load(ROOT / "episodes" / (k + ".npz"), allow_pickle=False) as f:
        m = json.loads(str(f["metadata"]))
        a, b = f["actions"], f["risks"]
    check(c, m, a, b)
    require(
        m["panel"] == signature
        and all(
            exported[field] == str(v)
            for field, v in {**c, **m}.items()
            if field != "case"
        ),
        f"Panel or CSV mismatch at {k}",
    )
    high = np.flatnonzero(b >= 0.5)
    # Descriptive only. The deployed policy has a continuous gate, not a 0.5 switch.
    t = int(8 * high[0]) if len(high) else None
    reopened = False
    if t:
        for g in a[:, 6::7].T:
            indices = np.flatnonzero(g[t : t + 24] > 0.40)
            if g[t - 1] < 0.18 and len(indices):
                j = t + int(indices[0])
                reopened |= bool(np.any(g[j + 1 : j + 161] < 0.18))
    return dict(
        task=c["task"],
        suite=c["suite"],
        sgr=m["success"],
        steps=m["steps"],
        high=t is not None,
        peak=float(b.max()),
        reclose=reopened,
    )


def counts(rows):
    wins = sum(r["sgr"] and not r["ref"] for r in rows)
    losses = sum(r["ref"] and not r["sgr"] for r in rows)
    a = sum(r["sgr"] for r in rows)
    b = sum(r["ref"] for r in rows)
    return dict(
        n=len(rows),
        sgr=a,
        nomos=b,
        both=a - wins,
        neither=len(rows) - a - losses,
        gained=wins,
        lost=losses,
        net=wins - losses,
        delta_pp=round(100 * (wins - losses) / len(rows), 4),
    )


def paired(rows):
    result = counts(rows)
    by_task = defaultdict(int)
    for r in rows:
        by_task[r["task"]] += int(r["sgr"]) - int(r["ref"])
    delta = np.array([by_task[t] for t in sorted(by_task)])
    draws = np.random.default_rng(SEED).choice(delta, size=(DRAWS, len(delta)))
    ci = np.quantile(draws.sum(1) * 100 / len(rows), [0.025, 0.975])
    wins, losses = result["gained"], result["lost"]
    same = [r["steps"] - r["ref_steps"] for r in rows if r["sgr"] and r["ref"]]
    return dict(
        **result,
        task_wins=int(sum(delta > 0)),
        task_ties=int(sum(delta == 0)),
        task_losses=int(sum(delta < 0)),
        task_bootstrap_95_pp=ci.round(3).tolist(),
        exact_mcnemar_two_sided=round(binomtest(wins, wins + losses).pvalue, 6)
        if wins + losses
        else 1.0,
        common_success_median_extra_steps=float(np.median(same)),
        common_success_mean_extra_steps=round(float(np.mean(same)), 3),
    )


def signal_counts(rows):
    return dict(
        high=sum(r["high"] for r in rows),
        high_success=sum(r["high"] and r["sgr"] for r in rows),
        reclose=sum(r["reclose"] for r in rows),
        reclose_success=sum(r["reclose"] and r["sgr"] for r in rows),
    )


def signals(rows):
    failed = [r["peak"] for r in rows if not r["sgr"]]
    passed = [r["peak"] for r in rows if r["sgr"]]
    # Descriptive only. The peak uses the entire rollout, including its length.
    auc = mannwhitneyu(failed, passed).statistic / (len(failed) * len(passed))
    return dict(
        **signal_counts(rows),
        high_failure=sum(r["high"] and not r["sgr"] for r in rows),
        peak_at_least_point_one=sum(r["peak"] >= 0.1 for r in rows),
        peak_vs_failure_auc=round(float(auc), 5),
    )


def main():
    sig, cases = panel()
    status = read(ROOT / "progress.json")
    require(
        status["state"] == "completed"
        and status["panel"] == sig
        and status["step"] == read(RUN / "models/best/policy.json")["step"]
        and status["total"] == status["done"] == TOTAL,
        "Unfinished or mismatched evaluation",
    )
    with (ROOT / "episodes.csv").open() as f:
        csv_rows = list(csv.DictReader(f))
    require(len(csv_rows) == len(cases) == TOTAL, "Incomplete CSV")
    with ThreadPoolExecutor(12) as pool:
        rows = list(
            pool.map(
                lambda pair: episode(*pair, sig), zip(cases, csv_rows, strict=True)
            )
        )
    base = reference(cases)
    groups = defaultdict(list)
    for r, c in zip(rows, cases, strict=True):
        other = base[key(c)]
        r.update(ref=other["success"], ref_steps=other["steps"])
        groups[r["task"]].append(r)
    require(sum(r["sgr"] for r in rows) == status["success"], "Invalid total")
    config = read(RUN / "run.json")["identity"]["config"]
    monitor = set(config["monitor"]["tasks"])
    info = read(RECOVERY.with_suffix(".json"))
    reset = set(info["tasks"])
    retry = set(info["counts"]["train/retry"])
    table = []
    for task, items in sorted(groups.items()):
        row = dict(task=task)
        for suite in SUITES:
            bucket = [r for r in items if r["suite"] == suite]
            part = counts(bucket)
            require(
                [part["sgr"], part["n"]] == status["suites"][suite]["tasks"][task]
                and part["n"] == TRIALS,
                f"Disagree with dashboard on {task}",
            )
            row.update(
                {
                    suite.removeprefix("demo_") + "_" + k: part[k]
                    for k in ("sgr", "nomos", "gained", "lost")
                }
            )
        row.update(
            **counts(items),
            **signal_counts(items),
            monitor=task in monitor,
            recovery_set=task in reset,
            trained_retry=task in retry,
        )
        table.append(row)
    subsets = {
        "not_in_model_selection": set(groups) - monitor,
        "not_in_recovery_collection": set(groups) - reset,
        "retry_supervised": retry,
        "except_hanging_mug": set(groups) - {"hanging_mug"},
    }
    seeds = Counter((c["task"], c["trial"], c["scene_seed"]) for c in cases)
    result = dict(
        panel=sig,
        step=status["step"],
        reference_job=SOURCE,
        reference_checkpoint=CHECKPOINT,
        csv_sha256=digest(ROOT / "episodes.csv"),
        instructions=instruction_audit(cases, rows),
        elapsed_seconds=round(status["updated"] - status["started"], 2),
        sgr_steps=sum(r["steps"] for r in rows),
        nomos_steps=sum(r["ref_steps"] for r in rows),
        bootstrap=dict(unit="task", draws=DRAWS, seed=SEED),
        thresholds=dict(
            high=0.5,
            closed_below=0.18,
            open_above=0.40,
            open_within=24,
            reclose_within=160,
        ),
        counts=dict(
            perfect=sum(r["sgr"] == r["n"] for r in table),
            at_least_90pct=sum(10 * r["sgr"] >= 9 * r["n"] for r in table),
            high_tasks=sum(r["high"] > 0 for r in table),
            same_scene_seed_across_suites=sum(n == 2 for n in seeds.values()),
        ),
        paired={},
        signals={},
        subsets={},
    )
    for suite in ("overall", *SUITES):
        items = rows if suite == "overall" else [r for r in rows if r["suite"] == suite]
        result["paired"][suite] = paired(items)
        result["signals"][suite] = signals(items)
    for kind, tasks in subsets.items():
        result["subsets"][kind] = dict(
            tasks=len(tasks), **counts([r for r in rows if r["task"] in tasks])
        )
    write(OUT / "robotwin50.json", result)
    with (OUT / "robotwin50.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(table, key=lambda row: (row["sgr"], row["task"])))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
