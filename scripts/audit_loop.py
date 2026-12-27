"""Recheck training provenance, native paired runs and web deployment in this workspace."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def training(root, run):
    folder = root / "checkpoints" / run
    settings = json.loads((folder / "settings.jsonl").read_text().splitlines()[-1])
    history = list(map(json.loads, (folder / "metrics.jsonl").read_text().splitlines()))
    policy = read(folder / "policy.json")
    assert (
        history[-1]["step"] == policy["step"]
        and sha(folder / "policy.safetensors") == policy["weights_sha256"]
    )
    assert sha(root / settings["data"] / "index.json") == policy["data_hash"]
    mem = defaultdict(list)
    for row in [settings["vram_after_cache"]] + [r["vram"] for r in history]:
        assert len(row) == settings["world_size"]
        for v in row:
            assert min(v["used_pct"], v["live_pct"]) >= 50
            mem[v["gpu"]].append(v)
    return dict(
        checkpoint=policy["weights_sha256"],
        initial=settings["initial_sha256"],
        mode=policy["mode"],
        step=policy["step"],
        data=settings["data"],
        manifest=policy["data_hash"],
        batch=settings["batch_per_gpu"],
        lr=settings["lr"],
        objective=policy["objective"],
        cache_seconds=settings["cache_s"],
        update_loop_seconds=history[-1]["elapsed_s"],
        bce=[history[0]["bce"], history[-1]["bce"]],
        flow=[history[0]["flow"], history[-1]["flow"]],
        gpu_min={
            i: {k: min(e[k] for e in series) for k in ["live_pct", "used_pct"]}
            for i, series in mem.items()
        },
    )


def web(folder, revision):
    weights = read(folder / "weights.json")
    assert (
        weights["revision"] == revision
        and weights["mode"] == "joint"
        and weights["decision"] == "rank"
    )
    assert read(folder / "status.json")["state"] == "completed"
    cfg = read(folder / "config.json")
    decisions = read(folder / "decisions.json")
    episodes = []
    for i in range(1, cfg["episodes"] + 1):
        record = read(folder / f"{i}.json")
        rows = [e for e in decisions if e["episode"] == i]
        assert [d["step"] for d in rows] == list(range(0, record["steps"], 6))
        for d in rows:
            assert (
                len(d["scores"]) == 4
                and d["selected"] == int(np.argmax(d["scores"]))
                and d["noise_scale"] == 0.25
            )
        assert (folder / f"{i}.mp4").stat().st_size > 0
        episodes.append(
            dict(
                **record,
                decisions=len(rows),
                nonfirst=sum(e["selected"] != 0 for e in rows),
            )
        )
    return dict(task=cfg["task"], episodes=episodes)


def aggregate(table):
    totals = defaultdict(lambda: defaultdict(int))
    for row in table:
        for arm in ("first", "rank"):
            for k in (
                "n",
                "successes",
                "replans",
                "nonfirst",
                "episodes_with_progress",
                "measured_events",
                "lag_applied",
            ):
                if k in row[arm]:
                    totals[f"lag{row['lag']}/{arm}"][k] += row[arm][k]
    return totals


def main():
    root = Path(__file__).resolve().parents[1]
    results = root / "results/closed_loop"
    runs = [
        "bc-five",
        "native-joint",
        "loop-v1",
        "check-fit-v2",
        "loop-eight",
        "loop-v2",
        "loop-no-action",
        "loop-no-image",
    ]
    train = {run: training(root, run) for run in runs}
    policy = read(root / "checkpoints/general/policy.json")
    revision = policy["weights_sha256"]
    assert (
        revision
        == train["loop-v2"]["checkpoint"]
        == train["check-fit-v2"]["checkpoint"]
        == sha(root / "checkpoints/general/policy.safetensors")
    )
    for key in ("initial", "manifest"):
        assert len({train[k][key] for k in runs[3:]}) == 1
    assert len(train["loop-eight"]["gpu_min"]) == 8
    data = read(root / "cache/loop-joint/index.json")
    per_task = defaultdict(lambda: defaultdict(int))
    for e in data["episodes"]:
        if e["split"] != "train" or e["source"] != "rollout":
            continue
        assert e["seed"] == 0
        t = per_task[e["task"]]
        t["positive"] += e["positive"]
        t["negative"] += len(e["observed"]) - e["positive"]
        t["corrections"] += len(e["taught"])
        if e["taught"]:
            assert e["variant"] == "miss_retry" and e["taught"] == [12]
            trace = read(Path(e["path"]).with_suffix(".json"))["decisions"]
            assert (
                trace[-1]["observed"] == 1
                and np.max(np.subtract(trace[-1]["before"][4:], trace[0]["before"][4:]))
                < 0.01
            )
    for name, val in policy["outcomes"].items():
        assert all(per_task[name][k] == v for k, v in val.items())
    checks = {}
    for name, n in [("pilot", 30), ("validation", 30), ("test", 60), ("transfer", 6)]:
        records = read(results / f"{name}-sim.json")
        assert sum(2 * r["paired"]["n"] for r in records) == n
        assert {r["checkpoint"] for r in records} == {
            train["loop-v1"]["checkpoint"] if name == "pilot" else revision
        }
        checks[name] = aggregate(records)
    assert (
        read(results / "general-test.json")["sha256"]
        == read(results / "recovery.json")["checkpoint"]
        == revision
    )
    jobs = {
        job: web(root.parent / "RoboDojo_AL/eval_result/web" / job, revision)
        for job in ["b557f102316d4225", "32ec5d81d5f143ac"]
    }
    report = dict(
        revision=revision, training=train, counts=per_task, simulation=checks, web=jobs
    )
    (results / "audit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        "Checked",
        len(train),
        "models,",
        len(jobs),
        "web jobs and",
        len(checks),
        "simulation suites.",
    )


if __name__ == "__main__":
    main()
