"""Audit the RT50 records and keep post hoc language probes separate from native evaluation."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def tally(rows):
    return dict(success=sum(x["success"] for x in rows), total=len(rows))


def episode(path, model):
    x = read(path)
    assert x["weights"] == model["weights_sha256"] and x["epoch"] == model["epoch"]
    action = np.load(path.with_suffix(".npy"))
    assert action.shape == (x["steps"], 14) and np.isfinite(action).all()
    assert path.with_suffix(".mp4").is_file()
    events = x["events"]
    assert [e["step"] for e in events] == list(range(0, len(action), 8))
    assert [e["euler_steps"] for e in events] == [3] + [1] * (len(events) - 1)
    assert x["steps"] <= x["limit"] and (x["success"] or x["steps"] == x["limit"])
    boundary = np.flatnonzero(action[:, 6::7].min(1) < 0.25)
    advances = [e["step"] for e in events if e["advanced"]]
    lift = next((e for e in events if e["query"] == 1), {})
    result = dict(
        seed=x["seed"],
        success=x["success"],
        steps=x["steps"],
        advances=advances,
        first_lift_p=lift.get("gate"),
        first_lift_forecast=lift.get("forecast"),
        first_close=int(boundary[0]) if boundary.size else None,
    )
    if "task" in x:
        assert model["step"] == x["step"]
        result.update(task=x["task"], rejected=x.get("rejected", []))
    if "branch" in x:
        np.testing.assert_array_equal(action[0, 6::7], x["first_gripper_commands"])
        result.update(
            first_jaw=x["first_gripper_commands"],
            branch=x["branch"],
            terminal_dz=x["terminal_dz"],
        )
    return result


def language_probe(root, model, diagnostics):
    epoch = model["epoch"]
    name = f"epoch-{epoch:04}"
    rows = []
    directory = root / "language_probe" / name
    for path in sorted(directory.glob("*/*.json")):
        row = episode(path, model)
        x = read(path)
        scene = root / "eval/matched" / name / f"grab_roller-{x['seed']}.json"
        ref = read(scene)
        assert ref["reference"][x["branch"]] == x["initial"]
        assert x["instruction"] == diagnostics["prompts"][x["prompt_id"]]
        if x["original"]:
            assert x["instruction"] == ref["instruction"]
        row.update(prompt=x["prompt_id"], original=x["original"], source=x["source"])
        rows.append(row)
    if not rows:
        return None
    pairs = {(x["seed"], x["prompt"], x["branch"]): x for x in rows}
    ids = diagnostics["epochs"][str(epoch)]["prompt_ids"]
    seeds = sorted({x["seed"] for x in rows})
    assert len(rows) == len(pairs) == 36 and len(seeds) == 3 and len(ids) == 6
    result = {}
    for source in ("recovery", "release"):
        selected = [x for x in rows if x["source"] == source]
        positive = [x for x in selected if x["branch"] == "normal"]
        missed = [x for x in selected if x["branch"] == "miss"]
        assert len(positive) == len(missed) == 9
        count = sum(
            min(x["first_jaw"]) >= 0.95
            and max(pairs[x["seed"], x["prompt"], "normal"]["first_jaw"]) <= 0.05
            for x in missed
        )
        result[source] = dict(
            normal=tally(positive), miss=tally(missed), reopen_only_after_miss=count
        )
    result["episodes"] = rows
    result["prompts"] = {i: diagnostics["prompts"][i] for i in ids}
    return result


def report(root):
    info = read(root / "settings.json")
    best = read(root / "best.json")
    progress = read(root / "progress.json")
    status = read(root / "evaluation.json")
    assert progress["state"] == status["state"] == "completed" and not status["errors"]
    assert progress["best"] == best["path"] and status["epoch"] == best["epoch"]
    model = read(root / best["path"] / "policy.json")
    with (root / best["path"] / "policy.safetensors").open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == model["weights_sha256"]
    history = [
        json.loads(line)
        for line in (root / "validation.jsonl").read_text().splitlines()
    ]
    assert min(history, key=lambda x: x["score"])["epoch"] == best["epoch"]
    assert [x["epoch"] for x in history] == list(range(1, progress["epoch"] + 1))
    metrics = [
        json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()
    ]
    ends = [m for m in metrics if m["batch"] == info["steps_per_epoch"]]
    assert len(ends) == len(history) and all(
        e["covered"] == info["windows"] for e in ends
    )
    groups = {}
    for path in sorted((root / "eval").glob("*/epoch-*")):
        group = path.parent.name
        meta = read(root / "checkpoints" / path.name / "policy.json")
        rows = [episode(f, meta) for f in sorted(path.glob("*.json"))]
        if group in ("confirm", "final"):
            assert meta["epoch"] == best["epoch"]
        groups.setdefault(group, {})[meta["epoch"]] = dict(**tally(rows), episodes=rows)
    final = groups["final"][best["epoch"]]["episodes"]
    assert len(final) == len(info["tasks"]) == 50 and {x["task"] for x in final} == set(
        info["tasks"]
    )
    assert groups["confirm"][best["epoch"]]["total"] == 9
    for x in final:
        assert x["rejected"] == list(range(980000, x["seed"]))
        assert len(x["advances"]) == 2
    failed = [x for x in final if not x["success"]]
    times = Counter(tuple(x["advances"]) for x in final)
    timing = dict(
        advance_times=[[*key, count] for key, count in times.most_common()],
        next_block=sum(b - a == 8 for a, b in (x["advances"] for x in final)),
        failure_steps=sum(x["steps"] for x in failed),
        failure_steps_after_advance=sum(x["steps"] - x["advances"][1] for x in failed),
        before_close=[
            x["task"]
            for x in final
            if x["first_close"] is None or x["advances"][1] <= x["first_close"]
        ],
    )
    fits = [read(p) for p in sorted((root / "fit").glob("*.json"))]
    diagnostics = read(root / "diagnostic.json")
    assert (
        diagnostics["epochs"][str(best["epoch"])]["weights"] == model["weights_sha256"]
    )
    return dict(
        epoch=progress["epoch"],
        step=progress["step"],
        reason=progress["reason"],
        best=best,
        weights=model["weights_sha256"],
        validation=history,
        fit=fits,
        native=groups,
        timing=timing,
        recorded_probes=diagnostics,
        paired_language=language_probe(root, model, diagnostics),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=Path("runs/rt50"))
    p.add_argument("--out", type=Path, default=Path("results/rt50.json"))
    args = p.parse_args()
    summary = report(args.run)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    tmp = args.out.with_suffix(".partial")
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.out)
    print(summary["timing"])
    if summary["paired_language"]:
        print({k: summary["paired_language"][k] for k in ("recovery", "release")})
