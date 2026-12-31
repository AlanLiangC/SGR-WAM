"""Reaudit native episodes and produce the paired SGR-WAM post-training tables.

Run with scripts/e2e_env.sh sourced. All training files and formal reports stay read-only.
"""

import argparse
import csv
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json

import numpy as np

from sgr.e2e import RECOVERY, read, write, digest
from sgr.e2e.evaluate import check_row
from sgr.e2e.report import compare, unique_first_frames
from sgr.e2e.sim import case, jobs
from sgr.feedback import RELEASE, manifest_hash
from sgr.feedback.scenes import location
from sgr.streams import run_dir
from sgr.streams.report import TAGS

OUT = Path("results")
BASE_KEYS = ("task", "start", "seed", "rgb", "instruction", "limit", "transfer")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def audit(root, c, docs):
    """Revalidate every log, trajectory, camera and video against its immutable panel."""
    refs = {}
    for panel in ("monitor", "heldout"):
        group = {
            case(j): read(location(root, j) / "scene.json") for j in jobs(c, panel)
        }
        p = root / "scenes" / f"{panel}.json"
        check(
            read(p)
            == {
                "n": len(group),
                "key": manifest_hash(group),
                "text": digest(p.with_suffix(".safetensors")),
            },
            str(p),
        )
        refs[panel] = group

    def verify(item):
        report, r = item
        name = case(r)
        tag = report["tag"]
        ref = refs[report["panel"]][name]
        f = root / "eval" / tag / f"{name}.json"
        row = read(f)
        check_row(tag, ref, row, f, report["weights"])
        check(
            row["rgb"] == ref["rgb"]
            and row["initial"] == ref["initial"]
            and row["language"] == "unseen",
            str(f),
        )
        check(
            not row["resets"] and not row["corrected"] and not row["interventions"],
            str(f),
        )
        base = docs[report["baseline"]]["records"][name]
        check(
            all(
                v == (base[k[5:]] if k.startswith("base_") else row[k])
                for k, v in r.items()
            ),
            str(f),
        )
        events = row["events"]
        check(
            all(
                math.isfinite(e["latency_ms"]) and e["latency_ms"] >= 0 for e in events
            ),
            str(f),
        )
        if report["mode"] == "release":
            check(
                report["weights"] == RELEASE
                and all(e["proposed"] == (i % 3 == 0) for i, e in enumerate(events)),
                str(f),
            )
        else:
            for i, e in enumerate(events):
                check(
                    e["proposed"]
                    and e["cold"] == (i == 0)
                    and e["action_forward_calls"] == (1 if i else 10)
                    and e["action_rows"] == 10
                    and ("risk" in e) == (report["mode"] != "no_semantic"),
                    str(f),
                )
        if report["panel"] == "heldout":
            return (tag, name, events)

    tasks = []
    for tag, doc in docs.items():
        rows = doc["records"]
        check(
            doc["verified"]
            and doc["tag"] == tag
            and rows.keys() == refs[doc["panel"]].keys()
            and len(rows) == doc["total"],
            tag,
        )
        check(sum(r["success"] for r in rows.values()) == doc["success"], tag)
        tasks.extend((doc, r) for r in rows.values())
    traces = defaultdict(dict)
    with ThreadPoolExecutor(6) as pool:
        for result in pool.map(verify, tasks):
            if result:
                tag, k, seq = result
                traces[tag][k] = seq
    return traces, len(tasks)


def history(root, run, done, docs):
    plan = run["plan"]
    log = [json.loads(t) for t in (root / "metrics.jsonl").read_text().splitlines()]
    check(log[-1]["step"] == plan["total"] == done["step"], "Incomplete metrics")
    check(
        all(x["step"] < y["step"] for x, y in zip(log, log[1:])), "Inconsistent order"
    )
    for row in log:
        check(
            all(
                math.isfinite(row[k])
                for k in ("action", "grad", "loss", "semantic", "retry")
            )
            and len(row["memory"]) == 8,
            "Invalid measurements",
        )
        video = row["video"]
        check(
            (video is not None) == (row["phase"] == "joint")
            and (video is None or math.isfinite(video)),
            "Video objective",
        )
    mem = [m for row in log for m in row["memory"]]
    series = [read(root / f"validation/step-{t:07}.json") for t in plan["eval"]]
    proof = read(root / "checks/accepted.json")
    check(
        proof["key"] == run["key"] == done["key"]
        and digest(root / "checks/accepted.json") == run["proof"],
        "Changed run",
    )
    check(
        proof["plan"] == plan
        and proof["passed"]
        and run["key"] == manifest_hash(run["identity"]),
        "Plan mismatch",
    )
    joint = plan["phases"][2]["start"] + 1
    eligible = []
    out = []
    first = dict(
        step=0,
        validation=proof["validation"],
        monitor=proof["initial"],
        replica=proof["initialized"],
    )
    for r in [first, *series]:
        v = r["validation"]
        m = r["monitor"]
        step = r["step"]
        key = manifest_hash(
            dict(mode=m["mode"], step=step, replica=r["replica"], training=run["key"])
        )
        check(
            m["weights"] == key and all(docs[m["tag"]][k] == a for k, a in m.items()),
            f"Monitor mismatch {step}",
        )
        if step >= joint:
            eligible.append(((m["success"], -m["losses"], -v["action"]), step))
        out.append(
            dict(
                step=step,
                ok=m["success"],
                wins=m["wins"],
                losses=m["losses"],
                validation=v,
            )
        )
    check(
        max(eligible, key=lambda x: x[0])[1] == done["selected"], "Unexpected selection"
    )
    for name, key in (("best", "selected"), ("final", "step")):
        meta = read(root / "models" / name / "model.json")
        snap = next(r for r in series if r["step"] == done[key])
        check(
            meta["key"] == run["key"]
            and meta["step"] == done[key]
            and meta["replica"] == snap["replica"],
            "Wrong model export",
        )
    for k, v in done["scores"].items():
        check(
            v["tag"] == TAGS[k] and all(docs[v["tag"]][t] == x for t, x in v.items()),
            "Changed test scores",
        )
        if k != "release":
            model = (
                proof["initialized"]
                if k == "initialized"
                else read(root / "models/best/model.json")["replica"]
            )
            check(
                v["step"] == (0 if k == "initialized" else done["selected"])
                and v["weights"]
                == manifest_hash(
                    dict(
                        mode=v["mode"],
                        step=v["step"],
                        replica=model,
                        training=run["key"],
                    )
                ),
                k,
            )

    def losses(rows):
        return {
            k: float(np.median([r[k] for r in rows]))
            for k in (
                "loss",
                "action",
                "video",
                "retry",
                "semantic",
                "grad",
                "throughput",
            )
        }

    regular = [r for r in log if r["phase"] == "joint" and r["choice_loss"] is None]
    check(len(regular) > 200, "Incomplete training")
    return dict(
        selected=done["selected"],
        key=done["key"],
        train_s=done["trained"] - run["start"],
        test_s=done["done"] - done["trained"],
        steps=plan["total"],
        logged=len(log),
        video_logged=sum(row["video"] is not None for row in log),
        min_live_pct=min(m["live_pct"] for m in mem),
        min_used_pct=min(m["used_pct"] for m in mem),
        peak_live_mib=max(m["peak_live_mib"] for m in mem),
        grad_max=max(r["grad"] for r in log),
        grad_gt_one=sum(r["grad"] > 1 for r in log),
        joint_start=joint,
        first100=losses(regular[:100]),
        last100=losses(regular[-100:]),
        monitor=out,
    )


def describe(traces, records):
    normal = [e["latency_ms"] for v in traces.values() for e in v[1:] if e["proposed"]]
    warm24 = [sum(e["latency_ms"] for e in v[3:6]) for v in traces.values()]
    check(all(len(v) >= 6 for v in traces.values()), "Short timing window")
    risk = {k: [e["risk"] for e in v if "risk" in e] for k, v in traces.items()}
    peaks = {k: max(v) for k, v in risk.items() if v}
    readings = [v for a in risk.values() for v in a]
    if readings:
        check(all(0 <= v <= 1 for v in readings), "Invalid current risk")
    return dict(
        success=sum(r["success"] for r in records.values()),
        ticks=sum(map(len, traces.values())),
        command_count=sum(r["steps"] for r in records.values()),
        cold_median_ms=float(np.median([v[0]["latency_ms"] for v in traces.values()])),
        warm_median_ms=float(np.median(normal)),
        warm_p90_ms=float(np.quantile(normal, 0.9)),
        ms_24_47_median=float(np.median(warm24)),
        mean_episode_policy_s=sum(e["latency_ms"] for v in traces.values() for e in v)
        / 1000
        / len(traces),
        risk_ge_half_ticks=sum(v >= 0.5 for v in readings) if readings else None,
        episodes_ge_half=sum(v >= 0.5 for v in peaks.values()) if peaks else None,
        high_and_failed=sum(
            v >= 0.5 and not records[k]["success"] for k, v in peaks.items()
        )
        if peaks
        else None,
    )


def forks(root, export):
    path = root / f"checks/forks-{export}.json"
    data = read(path)
    weights = read(root / f"models/{export}/model.json")
    check(
        data["script"] == digest(Path(__file__).with_name("analyze_stream_forks.py"))
        and data["weights"] == weights["sha"]
        and all(data[k] == weights[k] for k in ("key", "step")),
        str(path),
    )
    rows = data.pop("records")
    check([r["index"] for r in rows] == list(range(58)), "Incomplete forks")
    retry = [r for r in rows if 1 in r["label"]]

    def starts(samples):
        return len({(r["task"], r["start"]) for r in samples})

    data.update(
        forks=len(rows),
        starts=starts(rows),
        retry_starts=starts(retry),
        median_gripper_share=float(np.median([r["gripper_share"] for r in retry])),
        misses=[
            (r["task"], r["start"], 8 * r["tick"])
            for r in rows
            for answer, score in zip(r["label"], r["scores"]["full"], strict=True)
            if answer and (score[0] > 0) != (answer > 0)
        ],
    )
    return data


def high_risk(arch, table):
    from check_stream_risk import CONTROL, LIMIT, TAG, matched

    root = run_dir(arch)
    src = read(root / "done.json")["scores"]["trained"]["weights"]
    sig = manifest_hash(dict(source=src, zero_if_ge=LIMIT))
    paths = [
        root / "eval/heldout" / (case(r) + ".json")
        for r in table
        if r[arch + "_risk"] >= LIMIT
    ]
    rows, local = [], []
    for p in paths:
        ref = read(p)
        alt = root / "eval" / TAG / p.name
        check_row(TAG, ref, read(alt), alt, sig)
        rows.append(matched(p, alt))
        if (root / "eval" / CONTROL).is_dir():
            baseline = root / "eval" / CONTROL / p.name
            control = read(baseline)
            check_row(CONTROL, ref, control, baseline, src)
            result = matched(baseline, alt)
            result["reproduced_official_commands"] = (
                control["commands"] == ref["commands"]
            )
            local.append(result)
    return dict(threshold=LIMIT, versus_official=rows, versus_local=local)


def physics(table):
    """Compact measurements for every failed or outcome-changing OneFlow trial."""
    result = []
    for r in table:
        flip = r["oneflow"] != r["oneflow_off"]
        if r["oneflow"] and not flip:
            continue
        for tag in ["heldout", "heldout-ablation"] if flip else ["heldout"]:
            name = case(r) + ".json"
            rec = read(Path("cache/streams/replays") / tag / name)
            src = read(run_dir("oneflow") / "eval" / tag / name)
            x = np.asarray(rec.pop("observed"))
            check(
                rec["case"] == case(r)
                and len(x) == rec["steps"]
                and np.isfinite(x).all()
                and all(
                    rec[k] == src[k]
                    for k in ("tag", "steps", "seed", "success", "commands")
                ),
                name,
            )
            rec["first_high"] = next(
                (e["step"] for e in src["events"] if e.get("risk", 0) >= 0.5), None
            )
            rec["end"] = x[-1].tolist()
            task = r["task"]
            if task == "turn_switch":
                rec["min_remaining"] = float(x.min())
            elif task == "place_can_basket":
                rec["peak_basket_lift_m"] = float(x[:, 0].max())
            elif task == "scan_object":
                valid = (x[:, 0] > 0) & (x[:, 0] < 0.07) & (x[:, 2:] > 0).all(1)
                rec["best_axis_error_m"] = (
                    float(x[valid, 1].min()) if valid.any() else None
                )
            elif task == "move_stapler_pad":
                ok = (x[:, :3] < [0.02, 0.02, 0.01]).all(1)
                rec["best_orientation_at_target"] = (
                    float(x[ok, 3].min()) if ok.any() else None
                )
            elif task in ("put_object_cabinet", "place_phone_stand"):
                rec["after_command"] = {
                    str(i): x[i - 1].tolist()
                    for i in (128, 144, 216, 248, 280, 296, 304, 312, 320)
                    if i <= len(x)
                }
            result.append(rec)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Also check offline ablations and simulation replays",
    )
    args = parser.parse_args()
    reset = read(RECOVERY.with_suffix(".json"))
    retry = set(reset["counts"]["train/retry"])
    arch = "oneflow"
    rows = {}
    periods = {}
    summaries = {}
    root = run_dir(arch)
    run, done = read(root / "run.json"), read(root / "done.json")
    c = run["identity"]["config"]
    check(c["architecture"] == done["architecture"] == arch, "Wrong architecture")
    docs = {
        p.stem: read(p)
        for p in (root / "reports").glob("*.json")
        if p.stem in {"initial", "release", "warm", "final", *TAGS.values()}
        or p.stem.startswith("s0")
    }
    for d in docs.values():
        d["records"] = {case(r): r for r in d["records"]}
    traces, n = audit(root, c, docs)
    periods[arch] = dict(checked_episodes=n, **history(root, run, done, docs))
    check(
        docs["heldout"]["mode"] == docs["heldout-initial"]["mode"] == arch
        and docs["heldout-ablation"]["mode"] == "no_semantic",
        "Unexpected evaluation mode",
    )
    print(arch, n, "episodes validated", flush=True)
    modes = {
        "control": "fastwam",
        "heldout-initial": arch + "_init",
        "heldout-ablation": arch + "_off",
        "heldout": arch,
    }
    for tag, col in modes.items():
        data = docs[tag]["records"]
        if col not in summaries:
            summaries[col] = describe(traces[tag], data)
        for key, r in data.items():
            base = {k: r[k] for k in BASE_KEYS}
            if key not in rows:
                rows[key] = dict(
                    **base,
                    seen_retry=r["task"] in retry,
                    monitor_task=r["task"] in c["monitor"]["tasks"],
                )
            out = rows[key]
            check(
                all(out[k] == v for k, v in base.items())
                and out["transfer"] == (out["task"] not in reset["tasks"]),
                "Different trials",
            )
            out[col] = r["success"]
            out[col + "_steps"] = r["steps"]
            if col == "fastwam":
                out["fastwam_sha"] = r["commands"]
            if col == arch:
                out[col + "_changed"] = (
                    r["commands"]
                    != docs["heldout-ablation"]["records"][key]["commands"]
                )
                events = traces[tag][key]
                out[col + "_risk"] = max(e["risk"] for e in events)
                out[col + "_first_high"] = next(
                    (e["step"] for e in events if e["risk"] >= 0.5), None
                )
    table = list(rows.values())
    counts = Counter(r["task"] for r in table)
    check(len(counts) == 50 and set(counts.values()) == {2}, "Incomplete test")
    cohorts = {
        "all": table,
        "unique_rgb": unique_first_frames(table),
        "with_retry": [r for r in table if r["seen_retry"]],
        "reset_no_retry": [
            r for r in table if not r["seen_retry"] and not r["transfer"]
        ],
        "no_reset": [r for r in table if r["transfer"]],
        "monitor_tasks": [r for r in table if r["monitor_task"]],
        "other_tasks": [r for r in table if not r["monitor_task"]],
    }
    for s in sorted(set(r["start"] for r in table)):
        cohorts[str(s)] = [r for r in table if r["start"] == s]
    sets = {
        name: {"n": len(a), **{col: sum(r[col] for r in a) for col in summaries}}
        for name, a in cohorts.items()
    }
    for col, record in summaries.items():
        record["two_successes"] = sum(
            sum(r[col] for r in table if r["task"] == t) == 2 for t in counts
        )
        record["at_least_one"] = len({r["task"] for r in table if r[col]})
        if col == arch:
            record["changed_commands"] = sum(r[col + "_changed"] for r in table)
            wins = [r for r in table if not r["fastwam"] and r[col]]
            record["wins_over_release"] = dict(
                n=len(wins),
                already_at_init=sum(r[col + "_init"] for r in wins),
                retained_without_injection=sum(r[col + "_off"] for r in wins),
                reached_high_risk=sum(r[col + "_first_high"] is not None for r in wins),
                cases=[case(r) for r in wins],
            )
    contrasts = [
        ("fastwam", arch),
        ("fastwam", arch + "_off"),
        (arch + "_init", arch),
        (arch + "_off", arch),
        (arch + "_init", arch + "_off"),
    ]
    pairs = {
        a + "_to_" + b: {
            key: compare(cohorts[key], a, b) for key in ("all", "unique_rgb")
        }
        for a, b in contrasts
    }
    out = dict(runs=periods, conditions=summaries, cohorts=sets, comparisons=pairs)
    OUT.mkdir(exist_ok=True)
    write(OUT / "streams.json", out)
    with (OUT / "streams.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    if args.diagnostics:
        detail = dict(
            forks={arch: forks(root, "best")},
            high_risk={arch: high_risk(arch, table)},
            physics=physics(table),
        )
        write(OUT / "stream_diagnostics.json", detail)
        print(
            "Diagnostics verified. Use only matched prefixes for high-risk comparisons."
        )


if __name__ == "__main__":
    main()
