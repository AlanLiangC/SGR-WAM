"""Build joint-action windows and ordered, task-independent proxy milestones."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import h5py
import numpy as np
from safetensors.torch import save_file

from .language import embed
from .observations import (
    ACTION_DIM,
    CAMERAS,
    HEIGHT,
    WIDTH,
    demo_images,
    read_joints,
    text,
)

HORIZON = 24
SLOTS = 12


def fold(number):
    return {8: "val", 9: "test"}.get(number % 10, "train")


def milestones(actions, tip, n):
    """Prefer low contact -> lift -> release. Also cover pushes and taps.

    Each event is a weak target from a successful trajectory. Never treat a
    closed jaw in a reset rollout as proof that an object was lifted.
    """
    events = []
    for hand, g in enumerate((6, 13)):
        closed = actions[:, g] < 0.65
        h = tip[:, hand, 2]
        for begin in np.flatnonzero(closed & ~np.r_[False, closed[:-1]]):
            end = (
                begin + int(np.argmax(~closed[begin:]))
                if (~closed[begin:]).any()
                else len(h)
            )
            if end - begin < 4:
                continue
            if h[begin] < h[0] - 0.07:
                events.append((begin, "contact"))
                low = begin + int(h[begin : min(end, begin + 20)].argmin())
                up = np.flatnonzero(h[low:end] - h[low] >= 0.025)
                if len(up):
                    events.append((low + up[0], "lift"))
            else:
                # Motion with a preclosed hand. Find descending contacts and
                # withdrawals by hysteresis relative to the lowest tool height.
                floor = float(h[begin:end].min())
                if h[0] - floor < 0.05:
                    continue
                touching = False
                for i in range(begin, end):
                    if not touching and h[i] < floor + 0.014:
                        events.append((i, "contact"))
                        touching = True
                    if touching and h[i] > floor + 0.032:
                        events.append((i, "withdraw"))
                        touching = False
            if end < n:
                events.append((end, "release"))
    kept = []
    for t, label in sorted(events):
        if t < n - 3 and t >= 4 and (not kept or t - kept[-1][0] >= 5):
            kept.append((int(t), label))
    return kept[: SLOTS - 1]


def annotate(f, action, n):
    tips = []
    for arm in ("left", "right"):
        pose = f[f"state/{arm}_ee_poses"][:]
        w, x, y, z = pose[:, 3:].T
        axis = np.stack(
            [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], -1
        )
        tips.append(pose[:, :3] + 0.15757 * axis)
    return milestones(action, np.stack(tips, 1), n)


def process(job):
    path, root, row, create = job
    cv2.setNumThreads(1)
    with h5py.File(path) as f:
        if f["additional_info/frequency"][()] != 25:
            raise ValueError(f"Expected 25 Hz demonstration {path}")
        action = read_joints(f, "action")
        n = len(action) - HORIZON + 1
        if n <= 0:
            raise ValueError(f"Short demonstration {path}")
        events = annotate(f, action, n)
        sentence = text(f["instruction"][()])
        if create:
            dtype = np.dtype(
                [
                    ("start", "<i4"),
                    ("q", "<f4", (ACTION_DIM,)),
                    ("action", "<f4", (HORIZON, ACTION_DIM)),
                    ("y", "i1"),
                    ("teach", "?"),
                    ("rgb", "u1", (len(CAMERAS), HEIGHT, WIDTH, 3)),
                ],
                align=True,
            )
            x = np.zeros(n, dtype=dtype)
            x["start"] = np.arange(n)
            x["q"] = read_joints(f, "state")[:n]
            x["action"] = action[np.arange(n)[:, None] + np.arange(HORIZON)]
            x["rgb"] = demo_images(f, np.arange(n))
            x["y"], x["teach"] = -1, True
            np.save(root / row["file"], x, allow_pickle=False)
        elif row["size"] != n or not (root / row["file"]).is_file():
            raise ValueError(f"Stale window index {path}")
    return row | {"size": n, "path": str(path), "events": events, "sentence": sentence}


def stats(root, eps):
    q, delta, lo, hi = [], [], [], []
    for e in eps:
        if e["split"] != "train":
            continue
        a = np.load(root / e["file"], mmap_mode="r")
        s, u = a["q"].copy(), a["action"].copy()
        q.append(s)
        delta.append((u - s[:, None]).reshape(-1, ACTION_DIM))
        lo.append(u.min((0, 1)))
        hi.append(u.max((0, 1)))
    state = np.concatenate(q).astype(float)
    scale = np.sqrt((np.concatenate(delta).astype(float) ** 2).mean(0)).clip(0.03)
    return {
        k: v.tolist()
        for k, v in {
            "q_mean": state.mean(0),
            "q_std": state.std(0).clip(0.05),
            "scale": scale,
            "low": np.min(lo, 0),
            "high": np.max(hi, 0),
        }.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("cache/loop-dense"))
    p.add_argument(
        "--root",
        type=Path,
        default=Path(
            os.environ.get(
                "SGR_DATA_ROOT", "/inspire/dataset/robodojo/v1/data/RoboDojo"
            )
        ),
    )
    p.add_argument(
        "--tasks",
        nargs="+",
        default=[
            "deposit_coin",
            "insert_tubes",
            "press_by_number",
            "push_T",
            "stack_blocks",
        ],
    )
    p.add_argument("--holdout", nargs="*", default=["swap_T"])
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    base = args.base
    base.mkdir(exist_ok=True, parents=True)
    index = base / "index.json"
    jobs = []
    if index.is_file():
        meta = json.loads(index.read_text())
        if (
            meta["stride"] != 1
            or meta["horizon"] != HORIZON
            or set(meta["holdout"]) != set(args.holdout)
            or set(meta["tasks"]) - set(args.holdout) != set(args.tasks)
        ):
            raise ValueError("Use a fresh cache for a different task set or stride")
        for e in meta["episodes"]:
            if e["source"] != "demo":
                raise ValueError("Base must contain demonstrations only")
            jobs.append((Path(e["path"]), base, e, False))
    else:
        if set(args.tasks) & set(args.holdout):
            raise ValueError("Holdout cannot be trained")
        for t in sorted(args.tasks + args.holdout):
            files = sorted((args.root / t / "arx_x5/data").glob("episode_*.hdf5"))
            if not files:
                raise FileNotFoundError(t)
            for path in files:
                split = (
                    "transfer"
                    if t in args.holdout
                    else fold(int(path.stem.split("_")[-1]))
                )
                jobs.append(
                    (
                        path,
                        base,
                        {
                            "file": f"demo-{len(jobs):05}.npy",
                            "id": path.stem,
                            "task": t,
                            "split": split,
                            "source": "demo",
                        },
                        True,
                    )
                )
    with ProcessPoolExecutor(args.workers) as pool:
        records = list(pool.map(process, jobs))
    sentences = sorted({e["sentence"] for e in records})
    for e in records:
        e["text"] = sentences.index(e.pop("sentence"))
        for key in ("taught", "observed", "positive", "records_sha256"):
            e.pop(key, None)
    table = {
        "tasks": sorted(args.tasks),
        "holdout": args.holdout,
        "episodes": records,
        "horizon": HORIZON,
        "stride": 1,
        "sentences": sentences,
        "stats": meta["stats"] if index.is_file() else stats(base, records),
    }
    if not index.exists():
        index.write_text(json.dumps(table))
    print(
        "Ordered milestones",
        len(records),
        sum(len(e["events"]) for e in records),
        flush=True,
    )
    vectors = embed(sentences, device=args.device)
    save_file({"tokens": vectors}, base / "instruction.safetensors")
    (base / "semantic.json").write_text(json.dumps(table, indent=2) + "\n")


if __name__ == "__main__":
    main()
