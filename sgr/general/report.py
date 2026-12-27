"""Summarize native outcomes by task and disturbance without pooling incompatible runs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def observed_progress(row):
    """Count events on disjoint spans of *executed* commands, including replans."""
    from .rollout import outcome

    h, task = row["horizon"], row["task"]
    length = count = 0
    for event in row["decisions"]:
        if length == 0:
            before = np.asarray(event["before"])
        length += event["executed"]
        if length > h:
            raise ValueError("Need an execution period dividing the label horizon")
        if length == h or event is row["decisions"][-1]:
            after = np.asarray(event["after"])
            count += int(
                outcome(before, after, "progress", complete=length == h, task=task) == 1
            )
            length = 0
    return count


def summarize(paths):
    groups = defaultdict(dict)
    for path in sorted(paths):
        data = json.loads(path.read_text())
        if data.get("mode") not in ("collect", "evaluate") or "decisions" not in data:
            continue
        if data.get("truncated"):
            continue
        decisions = data["decisions"]
        if not decisions or sum(x["executed"] for x in decisions) != data["steps"]:
            raise ValueError(f"Incomplete episode {path}")
        key = (
            data["task"],
            data["seed"],
            data["mode"],
            data["objective"],
            data["lag"],
            data["at"],
        )
        arms = groups[key].setdefault(data["layout"], {})
        if data["policy"] in arms:
            raise ValueError(f"Duplicate arm {path}")
        arms[data["policy"]] = data
    if not groups:
        raise ValueError("No independent simulator logs in this directory")
    report = []
    for key, layouts in sorted(groups.items()):
        task, seed, mode, objective, lag, at = key
        all_rows = [x for arms in layouts.values() for x in arms.values()]
        signatures = {
            (
                x["checkpoint"],
                x["horizon"],
                x["decisions"][0]["execute"],
                x["decisions"][0]["candidates"],
                x.get("flow_steps"),
                x.get("noise_scale", 1.0),
            )
            for x in all_rows
        }
        if len(signatures) != 1:
            raise ValueError(f"Incompatible runs in {key}")
        item = dict(
            task=task,
            seed=seed,
            mode=mode,
            objective=objective,
            lag=lag,
            at=at,
            checkpoint=all_rows[0]["checkpoint"],
            replan=all_rows[0]["decisions"][0]["execute"],
            candidates=all_rows[0]["decisions"][0]["candidates"],
            noise_scale=all_rows[0].get("noise_scale", 1.0),
        )
        for arm in ("first", "rank"):
            rows = [d[arm] for d in layouts.values() if arm in d]
            if not rows:
                continue
            decisions = [event for x in rows for event in x["decisions"]]
            item[arm] = dict(
                n=len(rows),
                successes=sum(x["success"] for x in rows),
                mean_native_score=float(np.mean([x["score"] for x in rows])),
                lag_applied=sum(any(e["delay"] for e in x["decisions"]) for x in rows),
                replans=len(decisions),
                nonfirst=sum(e["selected"] != 0 for e in decisions),
            )
            if objective == "progress" and rows[0]["horizon"] % item["replan"] == 0:
                events = [observed_progress(x) for x in rows]
                item[arm].update(
                    episodes_with_progress=sum(x > 0 for x in events),
                    measured_events=sum(events),
                )
            if mode == "collect":
                item[arm]["labels"] = {
                    k: sum(x[k] for x in rows)
                    for k in ("positive", "negative", "unknown")
                }
        if "rank" in item and "first" in item:
            deltas = []
            for pair in layouts.values():
                if set(pair) != {"first", "rank"}:
                    raise ValueError(f"Incomplete pair in {key}")
                a, b = pair["first"], pair["rank"]
                if (
                    a["noise_seed"] != b["noise_seed"]
                    or a["instruction"] != b["instruction"]
                ):
                    raise ValueError(f"Mismatched noise or instructions in {key}")
                deltas.append(int(b["success"]) - int(a["success"]))
            item["paired"] = dict(
                n=len(deltas),
                wins=deltas.count(1),
                losses=deltas.count(-1),
                success_change_pp=float(100 * np.mean(deltas)),
            )
        report.append(item)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    body = (
        json.dumps(summarize(args.directory.rglob("*.json")), indent=2, allow_nan=False)
        + "\n"
    )
    print(body)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(body)


if __name__ == "__main__":
    main()
