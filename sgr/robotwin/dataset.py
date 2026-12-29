"""Convert RoboTwin 2.0 LeRobot sequences to dense SGR windows, including the last start."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
TASKS = ("grab_roller", "lift_pot", "press_stapler")
DTYPE = np.dtype(
    [
        ("start", "<i4"),
        ("q", "<f4", 14),
        ("action", "<f4", (24, 14)),
        ("teach", "?"),
        ("rgb", "u1", (3, 144, 192, 3)),
    ],
    align=True,
)


def windows(rgb, q, action):
    n = len(action)
    if (
        n < 5
        or q.shape != (n, 14)
        or action.shape != q.shape
        or rgb.shape != (n, 3, 144, 192, 3)
    ):
        raise ValueError("Mismatched RoboTwin observations and actions")
    if not np.isfinite(q).all() or not np.isfinite(action).all():
        raise ValueError("Invalid ALOHA trajectory")
    rows = np.empty(n, dtype=DTYPE)
    rows["rgb"], rows["q"], rows["teach"] = rgb, q, True
    rows["start"] = np.arange(n)
    rows["action"] = action[np.minimum(np.arange(n)[:, None] + np.arange(24), n - 1)]
    return rows


def decode(path, n):
    import av
    import cv2

    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        stream.thread_count = 1
        frames = [
            cv2.resize(
                f.to_ndarray(format="rgb24"), (192, 144), interpolation=cv2.INTER_AREA
            )
            for f in video.decode(stream)
        ]
    if len(frames) != n:
        raise ValueError(f"Unexpected frame count {path}: {len(frames)} vs {n}")
    return np.stack(frames)


def convert(job):
    import pyarrow.parquet as pq

    root, out, ep = job
    idx = ep["number"]
    n = ep["size"]
    dest = out / ep["file"]
    if dest.is_file():
        rows = np.load(dest, mmap_mode="r")
        if len(rows) != n or rows.dtype != DTYPE:
            raise ValueError(f"Invalid cache {dest}")
        return
    chunk = f"chunk-{idx // 1000:03d}"
    name = f"episode_{idx:06d}"
    cols = ["observation.state", "action", "episode_index", "frame_index"]
    data = pq.read_table(
        root / "data" / chunk / (name + ".parquet"), columns=cols, use_threads=False
    )
    q, a = [np.array(data[k].to_pylist(), dtype=np.float32) for k in cols[:2]]
    if not (
        np.array_equal(data[cols[2]].to_numpy(), np.full(n, idx))
        and np.array_equal(data[cols[3]].to_numpy(), np.arange(n))
        and np.array_equal(q[1:], a[:-1])
    ):
        raise ValueError(f"Check action alignment in {name}")
    rgb = np.stack(
        [
            decode(
                root
                / "videos"
                / chunk
                / ("observation.images." + cam)
                / (name + ".mp4"),
                n,
            )
            for cam in CAMERAS
        ],
        axis=1,
    )
    tmp = dest.with_suffix(".partial.npy")
    np.save(tmp, windows(rgb, q, a), allow_pickle=False)
    tmp.replace(dest)


def entries(root, simulator, tasks, count, val):
    info = json.loads((root / "meta/info.json").read_text())
    names = sorted(
        p.stem for p in (simulator / "description/task_instruction").glob("*.json")
    )
    if (
        info["robot_type"],
        info["fps"],
        info["chunks_size"],
        info["total_episodes"],
    ) != ("aloha", 50, 1000, 550 * len(names)):
        raise ValueError("Expected the ALOHA RoboTwin 2.0 LeRobot release")
    if not 0 < count <= 550 - val or val < 1 or not set(tasks) <= set(names):
        raise ValueError("Invalid train or validation set")
    # The release assigns a block of 550 consecutive episodes to each task.
    import re

    checks = {}
    for task in tasks:
        spec = json.loads(
            (simulator / "description/task_instruction" / (task + ".json")).read_text()
        )
        checks[task] = [
            re.compile(
                "".join(
                    ".+?" if p.startswith("{") else re.escape(p)
                    for p in re.split(r"(\{[^}]+\})", t)
                ),
                re.I,
            )
            for t in spec["seen"]
        ]
    with (root / "meta/episodes.jsonl").open() as f:
        for i, line in enumerate(f):
            task = names[i // 550]
            if task not in tasks or count <= i % 550 < 550 - val:
                continue
            data = json.loads(line)
            if data["episode_index"] != i or not any(
                r.fullmatch(s) for s in data["tasks"] for r in checks[task]
            ):
                raise ValueError(f"Task block mismatch at episode {i}")
            yield dict(
                number=i,
                id=f"lerobot_{i:06d}",
                task=task,
                source="demo",
                split="train" if i % 550 < count else "val",
                size=data["length"],
                sentence=data["tasks"][0],
                file=f"lerobot_{i:06d}.npy",
            )


def main():
    import cv2

    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", default=TASKS)
    p.add_argument("--train", type=int, default=264)
    p.add_argument("--val", type=int, default=8)
    p.add_argument("--workers", type=int, default=32)
    args = p.parse_args()
    root = Path(os.environ["ROBOTWIN_DATA"])
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    meta = list(
        entries(
            root, Path(os.environ["ROBOTWIN_ROOT"]), args.tasks, args.train, args.val
        )
    )
    if len(meta) != (args.train + args.val) * len(args.tasks):
        raise ValueError("Incomplete RoboTwin metadata")
    print(
        len(meta),
        "episodes",
        sum(e["size"] for e in meta if e["split"] == "train"),
        "training starts",
        flush=True,
    )
    with ThreadPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(pool.map(convert, [(root, out, e) for e in meta]), 1):
            if i % 50 == 0:
                print("Decoded", i, flush=True)
    (out / "lerobot.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("Finished", len(meta))


if __name__ == "__main__":
    main()
