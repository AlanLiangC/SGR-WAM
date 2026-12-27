"""Verify every recorded pair against its trajectory and summarize all layouts."""

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .benchmark import DOJO, ROOT, batch_files, complete

FPS = 25
PROBE_M = 0.012
LIFT_M = 0.08
TRAVEL_M = 0.06


def write(path, value, pretty=True):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2 if pretty else None, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def paired(left, right):
    """Equal layout weights. The statistic is the absolute success-rate difference."""
    delta = np.asarray(right, dtype=int) - np.asarray(left, dtype=int)
    gain = int((delta == 1).sum())
    loss = int((delta == -1).sum())
    changes = gain + loss
    tail = sum(math.comb(changes, i) for i in range(min(gain, loss) + 1))
    rng = np.random.default_rng(2307)
    boot = delta[rng.integers(0, len(delta), (20000, len(delta)))].mean(1)
    return dict(
        n=len(delta),
        gain=gain,
        loss=loss,
        difference=float(delta.mean()),
        interval_95=np.quantile(boot, [0.025, 0.975]).tolist(),
        sign_p=min(1.0, 2 * tail / 2**changes),
    )


def validate_video(path, n, decode):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        length = round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if (
            fps != FPS
            or length != n
            or cap.get(cv2.CAP_PROP_FRAME_WIDTH) != 960
            or cap.get(cv2.CAP_PROP_FRAME_HEIGHT) != 480
        ):
            raise ValueError(f"Video does not match trace {path}: {fps} Hz, {length}/{n}")
        if decode:
            read = 0
            while cap.grab():
                read += 1
            if read != n:
                raise ValueError(f"Truncated video {path}")
    finally:
        cap.release()


def inspect(stem, freeze, decode):
    if not complete(stem, freeze):
        raise FileNotFoundError(stem)
    info = json.loads(stem.with_suffix(".json").read_text())
    expected = f"s{info['seed']}_{info['layout']:02}_{info['policy']}_{info['fault']}"
    if expected != stem.name or bool(info["score"] == 100) != info["success"]:
        raise ValueError(f"Inconsistent native result {stem}")
    n = info["steps"]
    if n > 300 or (not info["success"] and n != 300):
        raise ValueError(f"Unexpected end in {stem}")
    with np.load(stem.with_suffix(".npz")) as d:
        pos, xyz, latency = d["coin"], d["xyz"], d["latency"]
        planned, applied = d["planned"], d["applied"]
        if (
            pos.shape != (n, 3)
            or xyz.shape != (n, 2, 3)
            or planned.shape != (n, 14)
            or applied.shape != planned.shape
        ):
            raise ValueError(f"Incomplete trace {stem}")
        if not all(np.isfinite(x).all() for x in (pos, xyz, latency, planned, applied)):
            raise ValueError(f"Invalid trajectory {stem}")
        meta = [*pos[0], *d["ori"][0], *d["bank"], *d["bank_q"]]
        wrist = d["wrist0"]
        if wrist.shape != (256, 256, 3) or not wrist.any():
            raise ValueError(f"Missing wrist frame {stem}")
    validate_video(stem.with_suffix(".mp4"), n, decode)
    dz = pos[:, 2] - pos[0, 2]
    events = info["decisions"]
    a = events[0]
    k = a["step"]
    hand = ["left", "right"].index(a["hand"])
    if k != (98 if a["relay"] else 104):
        raise ValueError(f"Wrong decision step {stem}")
    if not 1 <= len(events) <= 2 or len(events) != 1 + int(a["decision"] == "retry"):
        raise ValueError(f"Inconsistent number of decisions {stem}")
    if info["policy"] == "open" and a["decision"] != "carry":
        raise ValueError(f"Control changed the plan {stem}")
    if info["policy"] == "always" and [e["decision"] for e in events] != ["retry", "carry"]:
        raise ValueError(f"Missing unconditional retry {stem}")
    if info["policy"] == "probe":
        for i, e in enumerate(events):
            expected = "carry" if e["carry"] >= 0.5 else "retry" if i == 0 else "hold"
            if e["decision"] != expected:
                raise ValueError(f"Incorrect single-score decision {stem}")
    if info["policy"] == "world":
        for i, e in enumerate(events):
            expected = (
                "carry" if e["carry"] >= 0.5 else ("retry" if e["retry"] >= 0.5 and i == 0 else "hold")
            )
            if e["decision"] != expected:
                raise ValueError(f"Incorrect intervention {stem}")
    check = planned.copy().reshape(n, 2, 7)
    if info["fault"] == "shallow":
        check[64:k, hand, :6] = check[63, hand, :6]
    elif info["fault"] == "slip":
        check[k - 9 : k - 2, hand, -1] = 0.55
    elif info["fault"] == "delay":
        check[74 : k - 4, hand, -1] = 0.55
    np.testing.assert_array_equal(check.reshape(n, 14), applied, err_msg=stem.name)
    for e in events:
        t = e["step"]
        if e["held"] != (dz[t] >= PROBE_M) or e["lift_60"] != (dz[t + 60] >= LIFT_M):
            raise ValueError(f"Physical label mismatch {stem}")
    travel = np.linalg.norm(xyz[k : k + 61, hand, :2] - xyz[k, hand, :2], axis=1)
    moved = travel.max() >= TRAVEL_M
    empty = not a["held"]
    retry = a["decision"] == "retry"
    recovery = retry and events[1]["held"]
    horizontal_empty = bool(empty and moved and dz[k : k + 61].max() < LIFT_M)
    failcarry = empty and a["decision"] == "carry"
    lift = bool(dz[k:].max() >= LIFT_M)
    rec = {
        **{key: info[key] for key in ("seed", "layout", "policy", "fault", "steps", "score", "success")},
        "first_step": int(k),
        "first_hand": a["hand"],
        "relay": a["relay"],
        "carry": a["carry"],
        "retry_score": a["retry"],
        "decision": a["decision"],
        "rise_mm": a["rise_mm"],
        "travel_mm": float(travel.max() * 1000),
        "empty": empty,
        "empty_carry": failcarry,
        "empty_travel": horizontal_empty,
        "retry": retry,
        "retry_held": recovery,
        "hold": events[-1]["decision"] == "hold",
        "lift": lift,
        "lift_60": a["lift_60"],
        "second": events[1]["decision"] if retry else "",
    }
    # The time series are for display after the run. They are never observations.
    review = dict(
        stem=stem.name,
        steps=n,
        score=info["score"],
        success=info["success"],
        events=events,
        mm=np.round(dz * 1000, 1).tolist(),
    )
    return rec, review, np.asarray(meta), latency


def summarize(rows):
    counts = dict(n=len(rows), score=float(np.mean([r["score"] for r in rows])))
    for key in [
        "success",
        "empty",
        "empty_carry",
        "empty_travel",
        "retry",
        "retry_held",
        "hold",
        "lift",
    ]:
        counts[key] = int(sum(r[key] for r in rows))
    counts["missed_first"] = {
        key: int(sum(r["empty"] and r[key] for r in rows))
        for key in ["retry", "retry_held", "lift", "success", "hold"]
    }
    counts["false_retry"] = int(sum(not r["empty"] and r["retry"] for r in rows))
    counts["held_stopped"] = int(sum(not r["empty"] and r["decision"] == "hold" for r in rows))
    # Exact rule difference for each observed image, including images in the
    # unconditional groups. A separate rollout can change contact and pixels.
    counts["probe_differs_from_world"] = sum(r["carry"] < 0.5 and r["retry_score"] < 0.5 for r in rows)
    counts["first_decision"] = dict(Counter(r["decision"] for r in rows))
    counts["predictions"] = {}
    for action, key in [("carry", "carry"), ("retry", "retry_score")]:
        subset = [r for r in rows if r["decision"] == action]
        if not subset:
            continue
        p = np.array([r[key] for r in subset])
        y = np.array([r["lift_60"] for r in subset])
        counts["predictions"][action] = dict(
            n=len(p),
            positive=int(y.sum()),
            correct=int(((p >= 0.5) == y).sum()),
            fp=int(((p >= 0.5) & ~y).sum()),
            fn=int(((p < 0.5) & y).sum()),
            brier=float(((p - y) ** 2).mean()),
        )
    return counts


def statistics(results, spec):
    stats = {}
    for fault in spec["faults"]:
        comparison = {}
        arms = {}
        for policy in spec["policies"]:
            selection = [v for v in results if v[0]["fault"] == fault and v[0]["policy"] == policy]
            arms[policy] = selection
            rows = [v[0] for v in selection]
            table = summarize(rows)
            table["seed_counts"] = {
                str(seed): summarize([r for r in rows if r["seed"] == seed])["success"]
                for seed in spec["seeds"]
            }
            table["cpu_ms_q50_q95_q99"] = {}
            for label, values in (
                ("all", np.concatenate([v[3] for v in selection])),
                ("check", np.array([v[3][v[0]["first_step"]] for v in selection])),
            ):
                table["cpu_ms_q50_q95_q99"][label] = np.percentile(values * 1000, [50, 95, 99]).tolist()
            comparison[policy] = table
        base, guard = arms["open"], arms["world"]
        for x, y in zip(base, guard, strict=True):
            if (x[0]["seed"], x[0]["layout"]) != (y[0]["seed"], y[0]["layout"]):
                raise ValueError("Unpaired result")
        comparison["paired"] = paired([v[0]["success"] for v in base], [v[0]["success"] for v in guard])
        comparison["paired"]["both_miss"] = sum(
            x[0]["empty"] and y[0]["empty"] for x, y in zip(base, guard, strict=True)
        )
        comparison["paired"]["same_decision"] = sum(
            x[0]["decision"] == y[0]["decision"] for x, y in zip(base, guard, strict=True)
        )
        pose = np.stack([x[2] - y[2] for x, y in zip(base, guard, strict=True)])
        comparison["paired"]["max_initial_mm"] = {
            key: float(np.linalg.norm(pose[:, sl], axis=-1).max() * 1000)
            for key, sl in (("coin", slice(0, 3)), ("bank", slice(7, 10)))
        }
        for key in ("success", "empty_carry", "empty_travel"):
            comparison["paired"][key] = paired([v[0][key] for v in base], [v[0][key] for v in guard])
        for variant in ("always", "probe"):
            if variant not in arms:
                continue
            other = arms[variant]
            if [(v[0]["seed"], v[0]["layout"]) for v in other] != [
                (v[0]["seed"], v[0]["layout"]) for v in guard
            ]:
                raise ValueError(f"Unpaired {variant} ablation")
            comparison["paired"][variant + "_to_world"] = paired(
                [v[0]["success"] for v in other], [v[0]["success"] for v in guard]
            )
        stats[fault] = comparison
    return stats


def publish(review, source, rows, stats, *, transfer=False, refresh=False):
    if refresh:
        # Both experiments have original-policy recordings with the same names.
        # Keep distinct runs and their trajectories separate on disk.
        review = review / "timing"
    review.mkdir(parents=True, exist_ok=True)
    # Preserve the console's local Chinese typography, including offline use.
    font = DOJO / ".runtime/noto.ttf"
    if font.is_file() and shutil.which("pyftsubset"):
        subprocess.run(
            [
                "pyftsubset",
                str(font),
                f"--text-file={ROOT}/sgr/review.html",
                f"--output-file={review}/han.ttf",
            ],
            check=True,
        )
    else:
        shutil.copyfile(DOJO / "web/static/han.ttf", review / "han.ttf")
    shutil.copyfile(DOJO / "web/static/OFL.txt", review / "OFL.txt")
    cases = {}
    for rec, clip, _, _ in rows:
        key = (rec["seed"], rec["layout"], rec["fault"])
        group = cases.setdefault(key, dict(seed=key[0], layout=key[1], fault=key[2]))
        group[rec["policy"]] = clip
        # Save the exact pre-normalization RGB tensor at each check. These
        # lossless inspection images do not pass through the video codec.
        with np.load(source / (clip["stem"] + ".npz")) as d:
            for index, event in enumerate(clip["events"]):
                key = f"wrist{index}"
                if transfer:
                    side = int(event["hand"] == "right")
                    key = "first0" if index == 0 else f"w_{event['step']}_{side}"
                    if index > 0 and key not in d:
                        # The reference logger retains subsequent images only
                        # for closed low grasps. Never substitute a video crop.
                        continue
                rgb = d[key][64:192, 64:192]
                event["crop"] = f"{clip['stem']}_{index}.png"
                Image.fromarray(rgb).save(review / event["crop"])
        name = clip["stem"] + ".mp4"
        src, dst = source / name, review / name
        if not dst.exists() or not src.samefile(dst):
            tmp = dst.with_suffix(".part")
            tmp.unlink(missing_ok=True)
            try:
                os.link(src, tmp)
            except OSError:
                shutil.copyfile(src, tmp)
            tmp.replace(dst)
    data = dict(fps=FPS, stats=stats, cases=list(cases.values()), transfer=transfer, refresh=refresh)
    guard = transfer and not refresh
    write(review / ("fastwam.json" if guard else "results.json"), data, False)
    html = (ROOT / "sgr/review.html").read_text()
    embedded = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    page = review / ("fastwam.html" if guard else "index.html")
    tmp = page.with_suffix(".tmp")
    tmp.write_text(html.replace("/*RESULT_DATA*/null", embedded))
    tmp.replace(page)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, nargs="?", default=ROOT / "runs/main")
    parser.add_argument("--out", type=Path, default=ROOT / "results/main")
    parser.add_argument("--review", type=Path)
    parser.add_argument("--decode", action="store_true", help="decode every video frame")
    args = parser.parse_args()
    freeze = json.loads((args.source / "freeze.json").read_text())
    spec = freeze["spec"]
    stems = [
        p
        for seed in spec["seeds"]
        for p in batch_files(
            args.source, seed, spec["start"], spec["count"], spec["policies"], spec["faults"]
        )
    ]
    if len(stems) != len(set(stems)) or set(args.source.glob("s*_*.json")) != {
        s.with_suffix(".json") for s in stems
    }:
        raise ValueError("Missing or unexpected episodes. Check the frozen layout list.")
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda s: inspect(s, spec, args.decode), stems))
    stats = statistics(results, spec)
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "freeze.json", freeze)
    write(args.out / "metrics.json", stats)
    with (args.out / "episodes.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0][0]))
        writer.writeheader()
        for rec, _, _, _ in results:
            writer.writerow(rec)
    if args.review:
        publish(args.review, args.source, results, stats)
    for fault, summary in stats.items():
        for mode in spec["policies"]:
            d = summary[mode]
            print(
                fault,
                mode,
                d["n"],
                "success",
                d["success"],
                "empty",
                d["empty"],
                "carry",
                d["empty_carry"],
                "travel",
                d["empty_travel"],
                "retry",
                d["retry"],
                "held",
                d["retry_held"],
                "lift",
                d["lift"],
            )
        print("paired", summary["paired"]["success"])


if __name__ == "__main__":
    main()
