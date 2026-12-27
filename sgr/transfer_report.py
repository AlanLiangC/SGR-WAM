"""Audit the optional FastWAM transfer experiment against recorded physical traces."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .report import (
    DOJO,
    ROOT,
    LIFT_M,
    PROBE_M,
    TRAVEL_M,
    paired,
    publish,
    validate_video,
    write,
)


def distance(xy):
    return float(np.linalg.norm(xy - xy[:1], axis=1).max(initial=0))


def check_step(xyz, actions):
    """Independent replay of the first-lift trigger with the previous command."""
    grip = actions.reshape(-1, 2, 7)[:, :, -1]
    closed = np.flatnonzero(grip.min(axis=1) < 0.30)
    if not len(closed):
        return None, None
    hand = int(grip[closed[0]].argmin())
    before = np.flatnonzero(grip[:-1, hand] < 0.30) + 1
    z = xyz[before, hand, 2].astype(float)
    above = np.flatnonzero(z - np.minimum.accumulate(z) >= 0.023)
    return (int(before[above[0]]), hand) if len(above) else (None, None)


def progression(dz, xy, grip, queries, bank, k):
    """Require a *new* chunk and motion with the gripper still commanded closed.

    Distance is measured from the observation for the fresh query, never from
    the pre-query trajectory. Stop at the first open command or 60 ticks.
    """
    if k is None:
        return dict.fromkeys(
            (
                "closed_until",
                "new_query",
                "travel_mm",
                "post_query_mm",
                "closer_mm",
                "empty_travel",
                "requery_travel",
                "requery_toward_bank",
                "strict_toward_bank",
            )
        )
    ends = np.flatnonzero(grip[k:] >= 0.30)
    last = min(k + 60, k + int(ends[0]) if len(ends) else len(dz) - 1)
    query = next((t for t in queries if k <= t < last), None)
    motion, closer = 0.0, 0.0
    if query is not None:
        segment = xy[query : last + 1]
        motion = distance(segment)
        remaining = np.linalg.norm(segment - bank, axis=1)
        closer = float(remaining[0] - remaining.min())
    failed = bool(dz[k] < PROBE_M)
    low = bool(dz[k : last + 1].max() < LIFT_M)
    strict = bool(dz[k : last + 1].max() < PROBE_M)
    travel = distance(xy[k : last + 1])
    return dict(
        closed_until=last,
        new_query=query,
        travel_mm=1000 * travel,
        post_query_mm=1000 * motion,
        closer_mm=1000 * closer,
        empty_travel=failed and low and travel >= TRAVEL_M,
        requery_travel=failed and low and motion >= TRAVEL_M,
        requery_toward_bank=failed and low and closer >= TRAVEL_M,
        strict_toward_bank=strict and closer >= TRAVEL_M,
    )


def inspect(stem, decode):
    info = json.loads(stem.with_suffix(".json").read_text())
    mode, layout, seed = [info[key] for key in ("mode", "layout", "seed")]
    n = info["steps"]
    if (
        info["policy"] != "fastwam"
        or stem.name != f"s{seed}_{layout:02}_fastwam_{mode}"
        or (info["score"] == 100) != info["success"]
        or (n != 300 and not info["success"])
        or not 0 < n <= 300
    ):
        raise ValueError(f"Inconsistent native result {stem}")
    scene = (
        DOJO / f"Assets/Eval_Layout/RoboDojo/arx_x5/{seed}/deposit_coin_{layout}.json"
    )
    # Geometry is used after the experiment only, to measure direction of travel.
    meta = json.loads(scene.read_text())
    bank = np.array(meta["Geometry"]["piggy_bank"][0]["default_pos"][:2])
    with np.load(stem.with_suffix(".npz")) as traces:
        pos, act, xyz, q, query = [
            traces[key] for key in ("coin", "planned", "xyz", "q", "query")
        ]
        if (
            pos.shape != (n, 3)
            or xyz.shape != (n, 2, 3)
            or act.shape != (n, 14)
            or q.shape != act.shape
            or query.shape != (n,)
            or not all(np.isfinite(x).all() for x in (pos, act, xyz, q))
        ):
            raise ValueError(f"Invalid trajectory {stem}")
        dz = pos[:, 2] - pos[0, 2]
        if abs(info["max_rise_mm"] - 1000 * dz.max()) > 1e-3:
            raise ValueError(f"Height mismatch {stem}")
        k, side = check_step(xyz, act)
        event = info["check"]
        if (k is None) != (event is None):
            raise ValueError(f"Incorrect first check {stem}")
        switch = k is not None and mode == "guard" and event["carry"] < 0.5
        refresh = k is not None and mode == "refresh" and event["carry"] < 0.5
        expected_queries = list(range(0, k if switch else n, 24))
        if refresh:
            expected_queries = list(range(0, k, 24)) + list(range(k, n, 24))
            if event["discarded"] != -k % 24:
                raise ValueError(f"Queue mismatch {stem}")
        if (
            info["queries"] != expected_queries
            or np.flatnonzero(query).tolist() != expected_queries
        ):
            raise ValueError(f"Unexpected action chunk boundaries {stem}")
        if len(info["followup"]) > int(switch):
            raise ValueError(f"Unexpected recheck {stem}")
        events = []
        grip = act.reshape(-1, 2, 7)[:, side, -1] if side is not None else None
        xy = xyz[:, side, :2] if side is not None else None
        movement = progression(dz, xy, grip, expected_queries, bank, k)
        if event:
            if (
                event["step"] != k
                or side != ["left", "right"].index(event["hand"])
                or abs(event["rise_mm"] - dz[k] * 1000) > 1e-3
                or event["decision"]
                != ("rescan" if switch else "refresh" if refresh else "carry")
                or not 0 <= event["carry"] <= 1
            ):
                raise ValueError(f"Inconsistent first check {stem}")
            events.append(dict(event, attempt=1, held=bool(dz[k] >= PROBE_M)))
            if traces["first0"].shape != (256, 256, 3) or not traces["first0"].any():
                raise ValueError(f"Invalid wrist input {stem}")
        for f in info["followup"]:
            t = f["step"]
            if (
                f["decision"] != ("carry" if f["carry"] >= 0.5 else "hold")
                or k >= t
                or t >= n
            ):
                raise ValueError(f"Invalid second check {stem}")
            events.append(
                dict(f, rise_mm=float(1000 * dz[t]), held=bool(dz[t] >= PROBE_M))
            )
    validate_video(stem.with_suffix(".mp4"), n, decode)
    empty = k is not None and not events[0]["held"]
    recovered = bool(len(events) == 2 and events[1]["held"])
    row = dict(
        seed=seed,
        layout=layout,
        policy="world" if mode == "guard" else mode,
        fault="natural",
        steps=n,
        queries=len(expected_queries),
        success=info["success"],
        score=info["score"],
        check=k,
        hand=event["hand"] if event else None,
        rise_mm=event["rise_mm"] if event else None,
        carry=event["carry"] if event else None,
        decision=event["decision"] if event else None,
        discarded=event.get("discarded") if refresh else None,
        empty=empty,
        empty_carry=empty and not (switch or refresh),
        retry=switch,
        retry_held=recovered,
        followup=events[1]["decision"] if len(events) > 1 else None,
        lift=bool(dz.max() >= LIFT_M),
        max_rise_mm=info["max_rise_mm"],
        **movement,
    )
    review = dict(
        stem=stem.name,
        steps=n,
        score=info["score"],
        success=info["success"],
        events=events,
        mm=np.round(dz * 1000, 1).tolist(),
        queries=expected_queries,
        motion={k: row[k] for k in movement},
    )
    return row, review, pos[0], None


def statistics(entries, comparison="world"):
    arms = {
        p: [r[0] for r in entries if r[0]["policy"] == p] for p in ["open", comparison]
    }
    stats = {}
    for policy, rows in arms.items():
        summary = dict(
            n=len(rows),
            checks=sum(r["check"] is not None for r in rows),
            score=float(np.mean([r["score"] for r in rows])),
        )
        for key in (
            "success",
            "lift",
            "empty",
            "empty_carry",
            "retry",
            "retry_held",
            "empty_travel",
            "requery_travel",
            "requery_toward_bank",
            "strict_toward_bank",
        ):
            summary[key] = sum(bool(r[key]) for r in rows)
        misses = [r for r in rows if r["empty"]]
        summary["missed_first"] = {
            key: sum(r[key] for r in misses)
            for key in ("success", "lift", "retry", "retry_held")
        }
        summary["false_retry"] = sum(r["retry"] and not r["empty"] for r in rows)
        summary["successful_rescan"] = sum(r["retry"] and r["success"] for r in rows)
        summary["rechecked"] = sum(r["followup"] is not None for r in rows)
        if policy == "refresh":
            dropped = [r["discarded"] for r in rows if r["discarded"] is not None]
            summary["refresh"] = len(dropped)
            early = [r for r in rows if (r["discarded"] or 0) > 0]
            summary["earlier_query"] = len(early)
            summary["among_earlier"] = {
                k: sum(bool(r[k]) for r in early)
                for k in (
                    "empty",
                    "lift",
                    "success",
                    "requery_travel",
                    "strict_toward_bank",
                )
            }
            summary["among_earlier"]["opens_before_60"] = sum(
                r["closed_until"] < r["check"] + 60
                and r["closed_until"] < r["steps"] - 1
                for r in early
            )
            summary["discarded_q0_q50_q100"] = (
                np.percentile(dropped, [0, 50, 100]).tolist() if dropped else []
            )
        summary["low_carry_given_empty"] = sum(r["carry"] < 0.5 for r in misses)
        summary["high_carry_given_held"] = sum(
            r["carry"] >= 0.5 for r in rows if r["check"] is not None and not r["empty"]
        )
        stats[policy] = summary
    left, right = arms.values()
    if [(r["seed"], r["layout"]) for r in left] != [
        (r["seed"], r["layout"]) for r in right
    ]:
        raise ValueError("Unpaired reference")
    stats["paired"] = {
        key: paired([bool(r[key]) for r in left], [bool(r[key]) for r in right])
        for key in ("success", "lift", "empty_travel")
    }
    stats["paired"]["both_miss"] = sum(
        a["empty"] and b["empty"] for a, b in zip(left, right, strict=True)
    )
    stats["paired"]["max_initial_mm"] = float(
        1000
        * max(
            np.linalg.norm(a[2] - b[2])
            for a, b in zip(entries[::2], entries[1::2], strict=True)
        )
    )
    return {"natural": stats}


def provenance():
    from web.weights import root_for

    base = (
        root_for("FastWAM", dict(task="deposit_coin", seed=0))
        / "RoboDojo-sim-arx_x5-joint-0"
    )
    files = [
        base / "checkpoints/weights/step_020000.pt",
        base / "dataset_stats.json",
        DOJO / "XPolicyLab/policy/FastWAM/model.py",
        ROOT / "sgr/reference.py",
        ROOT / "sgr/transfer.py",
        ROOT / "scripts/reference.sh",
        ROOT / "scripts/fastwam.sh",
        ROOT / "checkpoints/coin/actor.safetensors",
        ROOT / "checkpoints/coin/world.safetensors",
    ]
    sha = {}
    for path in files:
        with path.open("rb") as f:
            sha[str(path.relative_to(ROOT.parent))] = hashlib.file_digest(
                f, "sha256"
            ).hexdigest()
    return sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, nargs="?", default=ROOT / "runs/transfer")
    p.add_argument("--out", type=Path, default=ROOT / "results/transfer")
    p.add_argument("--start", type=int, default=8)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--decode", action="store_true")
    p.add_argument("--review", type=Path)
    p.add_argument(
        "--refresh",
        action="store_true",
        help="Compare an immediate FastWAM replan with the original",
    )
    args = p.parse_args()
    if args.refresh and args.out.resolve() == (ROOT / "results/transfer").resolve():
        args.out = ROOT / "results/refresh"
    if args.refresh and args.source.resolve() == (ROOT / "runs/transfer").resolve():
        args.source = ROOT / "runs/refresh"
    stems = [
        args.source / f"s0_{i:02}_fastwam_{mode}"
        for i in range(args.start, args.start + args.count)
        for mode in ("open", "refresh" if args.refresh else "guard")
    ]
    if set(args.source.glob("s*_*.json")) != {s.with_suffix(".json") for s in stems}:
        raise ValueError("Missing or unexpected transfer episodes")
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        entries = list(pool.map(lambda s: inspect(s, args.decode), stems))
    args.out.mkdir(parents=True, exist_ok=True)
    stats = statistics(entries, "refresh" if args.refresh else "world")
    print(json.dumps(stats, indent=2), flush=True)
    write(args.out / "metrics.json", stats)
    with (args.out / "episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(entries[0][0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(r[0] for r in entries)
    if args.review:
        publish(
            args.review,
            args.source,
            entries,
            stats,
            transfer=True,
            refresh=args.refresh,
        )
    if args.source.resolve() in (
        (ROOT / "runs/transfer").resolve(),
        (ROOT / "runs/refresh").resolve(),
    ):
        manifest = args.out / "sha256.json"
        current = provenance()
        if not manifest.exists():
            write(manifest, current)
        else:
            for name, digest in json.loads(manifest.read_text()).items():
                if current[name] != digest:
                    old = args.out / "frozen" / (Path(name).name + ".txt")
                    if (
                        not old.is_file()
                        or hashlib.sha256(old.read_bytes()).hexdigest() != digest
                    ):
                        raise ValueError(f"Unaccounted change in {name}")


if __name__ == "__main__":
    main()
