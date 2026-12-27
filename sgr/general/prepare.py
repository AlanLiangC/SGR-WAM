"""Build immutable per-episode windows and a deduplicated local language cache."""

import argparse
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .data import UNKNOWN, VERSION, describe, index, records, split_for, statistics
from .language import embed, text_root
from .observations import ACTION_DIM, demo_images, read_joints, text

ROOT = Path(
    os.environ.get("SGR_DATA_ROOT", "/inspire/dataset/robodojo/v1/data/RoboDojo")
)


def apply_annotations(rows, labels):
    mapping = {int(t): i for i, t in enumerate(rows["start"])}
    for start, entry in labels.items():
        if start not in mapping:
            raise ValueError(f"No complete recorded window at {start}")
        i = mapping[start]
        y = entry["y"]
        rows["y"][i] = y
        rows["teach"][i] = entry.get("imitate", bool(rows["teach"][i]) and y != 0)


def annotations(paths, horizon):
    # Every label is tied to an observed command sequence and a fixed future horizon.
    table = defaultdict(dict)
    for path in paths:
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            d = json.loads(line)
            name, t = (d["task"], d["episode"]), d["start"]
            if (
                type(t) is not int
                or t < 0
                or d["horizon"] != horizon
                or t in table[name]
                or type(d["y"]) is not int
                or d["y"] not in (UNKNOWN, 0, 1)
                or ("imitate" in d and type(d["imitate"]) is not bool)
                or (d.get("imitate") and d["y"] != 1)
            ):
                raise ValueError(
                    f"{path}:{number} invalid, repeated or unverified label"
                )
            table[name][t] = d
    return table


def demonstration(path, horizon, stride, labels):
    with h5py.File(path) as handle:
        q, actions = [read_joints(handle, n) for n in ("state", "action")]
        if (
            q.shape != actions.shape
            or q.ndim != 2
            or handle["additional_info/frequency"][()] != 25
        ):
            raise ValueError(
                f"{path} requires aligned 25 Hz joint readings and commands"
            )
        n = len(q) - horizon + 1
        if n <= 0 or any(t < 0 or t >= n for t in labels):
            raise ValueError(
                f"{path} has no full {horizon}-step window at the requested start"
            )
        starts = np.asarray(sorted(set(range(0, n, stride)).union(labels)), dtype=int)
        rows = records(len(starts), horizon)
        rows["start"], rows["q"] = starts, q[starts]
        rows["action"] = actions[starts[:, None] + np.arange(horizon)]
        rows["rgb"] = demo_images(handle, starts)
        rows["y"], rows["teach"] = UNKNOWN, True
        apply_annotations(rows, labels)
        return rows, text(handle["instruction"][()])


def write_demo(job):
    cv2.setNumThreads(1)
    path, target, horizon, stride, labels, meta = job
    rows, instruction = demonstration(path, horizon, stride, labels)
    with target.open("wb") as f:
        np.save(f, rows, allow_pickle=False)
    return meta | describe(rows) | dict(instruction=instruction, file=target.name)


def label_totals(items):
    result = Counter()
    for ep in items:
        result.update(
            episodes=1,
            windows=ep["size"],
            imitate=len(ep["taught"]),
            yes=ep["positive"],
            no=len(ep["observed"]) - ep["positive"],
        )
    return dict(result)


def build(args):
    root, out = args.root.resolve(), args.out.resolve()
    if (
        args.horizon < 1
        or args.stride < 1
        or args.workers < 1
        or (args.limit is not None and args.limit < 1)
    ):
        raise ValueError("Horizon, stride, workers and limit must be positive")
    base = index(args.base) if args.base else None
    if base:
        if args.tasks or args.holdout or args.limit or args.encoder:
            raise ValueError(
                "--base reuses the selected episodes, split and text encoder"
            )
        if any(ep["source"] != "demo" or ep["observed"] for ep in base["episodes"]):
            raise ValueError("--base must be an unlabelled demo cache")
        args.tasks, args.holdout, args.encoder = (
            base["tasks"],
            base["holdout"],
            base["text_model"],
        )
        args.horizon, args.stride = base["horizon"], base["stride"]
    tasks = args.tasks or sorted(
        p.name for p in root.iterdir() if (p / "arx_x5/data").is_dir()
    )
    if (
        not tasks
        or len(set(tasks)) != len(tasks)
        or not set(args.holdout).issubset(tasks)
    ):
        raise ValueError(
            "Supply unique task directories and include the held-out tasks in that list"
        )
    if any(Path(t).name != t or t in (".", "..") for t in tasks):
        raise ValueError("Task names must be directory names")
    if (out / "index.json").exists():
        raise FileExistsError(
            f"Prepared data already exists at {out}. Select a new --out"
        )
    out.mkdir(parents=True, exist_ok=True)
    table = annotations(args.labels, args.horizon)
    jobs, episodes = [], []
    if base:
        for ep in base["episodes"]:
            labels = table.pop((ep["task"], ep["id"]), {})
            if labels:
                # Off-grid annotations can add windows. Only re-decode this episode.
                meta = {k: ep[k] for k in ("task", "id", "source", "path", "split")}
                jobs.append(
                    (
                        Path(ep["path"]),
                        out / Path(ep["file"]).name,
                        args.horizon,
                        args.stride,
                        labels,
                        meta,
                    )
                )
            else:
                episodes.append(
                    dict(
                        ep,
                        instruction=base["sentences"][ep["text"]],
                        file=str((args.base / ep["file"]).resolve()),
                    )
                )
    else:
        for task in sorted(tasks):
            files = sorted((root / task / "arx_x5/data").glob("episode_*.hdf5"))[
                : args.limit
            ]
            if not files:
                raise FileNotFoundError(
                    f"No demonstrations found for {task} under {root}"
                )
            for path in files:
                demo = int(path.stem.rsplit("_", 1)[1])
                meta = dict(
                    task=task,
                    id=path.stem,
                    source="demo",
                    path=str(path),
                    split=split_for(task, demo=demo, heldout=args.holdout),
                )
                jobs.append(
                    (
                        path,
                        out / f"demo-{len(jobs):05d}.npy",
                        args.horizon,
                        args.stride,
                        table.pop((task, path.stem), {}),
                        meta,
                    )
                )
    print(f"Preparing {len(jobs)} demonstrations on {len(tasks)} tasks", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for ep in pool.map(write_demo, jobs):
            episodes.append(ep)
            if len(episodes) % 50 == 0:
                print(f"{len(episodes)} / {len(jobs)}", flush=True)

    seen = {(ep["task"], ep["id"]) for ep in episodes}
    demo_splits = {(ep["task"], ep["id"]): ep["split"] for ep in episodes}
    for folder in args.rollouts:
        included = 0
        paths = sorted(folder.resolve().rglob("*.npz"))
        if not paths:
            raise FileNotFoundError(f"No rollout records in {folder}")
        for path in paths:
            with np.load(path, allow_pickle=False) as z:
                meta = json.loads(z["metadata"].item())
                task = meta["task"]
                if task not in tasks:
                    continue
                split = split_for(task, seed=meta["seed"], heldout=args.holdout)
                if (
                    meta.get("source_demo")
                    and demo_splits.get((task, meta["source_demo"])) != split
                ):
                    raise ValueError(
                        f"Source demonstration and replay splits disagree in {path}"
                    )
                # On the button task progress is exactly the native predicate.
                equivalent = (
                    task == "press_by_number"
                    and meta["objective"] == "native"
                    and args.objective == "progress"
                )
                if meta["horizon"] != args.horizon or (
                    meta["objective"] != args.objective and not equivalent
                ):
                    raise ValueError(
                        f"Mismatch in outcome definition or horizon in {path}"
                    )
                key = task, meta["id"]
                if key in seen:
                    raise ValueError(f"Duplicate rollout {key}")
                seen.add(key)
                included += 1
                rows = z["rows"]
                if rows.dtype != records(0, args.horizon).dtype or rows.ndim != 1:
                    raise ValueError(f"Unexpected rollout schema {path}")
                apply_annotations(rows, table.pop(key, {}))
                name = f"rollout-{len(episodes):05d}.npy"
                np.save(out / name, rows, allow_pickle=False)
                episodes.append(
                    dict(
                        **describe(rows),
                        id=meta["id"],
                        task=task,
                        source="rollout",
                        path=str(path),
                        file=name,
                        seed=meta["seed"],
                        layout=meta["layout"],
                        origin=meta.get("mode", "collect"),
                        source_demo=meta.get("source_demo"),
                        variant=meta.get("policy"),
                        split=split,
                        instruction=text(meta["instruction"]),
                    )
                )
        if not included:
            raise ValueError(f"No matching tasks in {folder}")
    if table:
        raise ValueError(f"Labels refer to missing episodes: {list(table)[:5]}")
    sentences = sorted(set(ep["instruction"] for ep in episodes))
    for ep in episodes:
        ep["text"] = sentences.index(ep.pop("instruction"))
    summary = {
        k: label_totals(ep for ep in episodes if ep["split"] == k)
        for k in ("train", "val", "test", "transfer")
    }
    print(json.dumps(summary, indent=2), flush=True)
    stats = statistics(out, episodes)
    known = {}
    if base:
        old = load_file(args.base / "instructions.safetensors")["vectors"]
        known = dict(zip(base["sentences"], old, strict=True))
    missing = [s for s in sentences if s not in known]
    if missing:
        known.update(
            zip(missing, embed(missing, args.encoder, args.device), strict=True)
        )
    vectors = torch.stack([known[s] for s in sentences])
    save_file({"vectors": vectors}, out / "instructions.safetensors")
    manifest = dict(
        version=VERSION,
        horizon=args.horizon,
        stride=args.stride,
        action_dim=ACTION_DIM,
        tasks=sorted(tasks),
        holdout=sorted(args.holdout),
        objective=args.objective,
        episodes=episodes,
        stats=stats,
        sentences=sentences,
        summary=summary,
        text_model=str(text_root(args.encoder)),
        text_dim=vectors.shape[-1],
    )
    temp = out / "index.tmp"
    temp.write_text(json.dumps(manifest, allow_nan=False, ensure_ascii=False) + "\n")
    temp.replace(out / "index.json")
    print(f"Saved {out}, {len(sentences)} cached instructions")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--base",
        type=Path,
        help="Reuse demo arrays and cached text from a demo-only run",
    )
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", help="Default: all task directories")
    p.add_argument("--holdout", nargs="*", default=[])
    p.add_argument("--labels", nargs="+", type=Path, default=[])
    p.add_argument("--rollouts", nargs="+", type=Path, default=[])
    p.add_argument("--objective", default="native")
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--stride", type=int, default=8)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, help="Per-task limit for smoke tests")
    p.add_argument("--encoder", type=Path)
    p.add_argument("--device", default="cpu", help="Language cache only")
    build(p.parse_args())


if __name__ == "__main__":
    main()
