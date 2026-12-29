"""Join offline demos and live successful qpos replays. Train and validation stay separate."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.torch import save_file

from ..language import embed
from ..prepare import stats
from ..train import save
from .dataset import windows


def events(q, dz=None):
    # Ignore initial half-closing. Mark the approach to the final close,
    # then a measured lift only when object telemetry is available.
    jaw = q[:, 6::7].min(1)
    reached = np.flatnonzero(jaw < 0.25)
    if not len(reached):
        return []
    begin = int(reached[0])
    while begin > 1 and jaw[begin - 1] - jaw[begin] > 1e-4:
        begin -= 1
    result = [[begin, "closing"]]
    if dz is not None and dz.size:
        lift = np.flatnonzero((dz.max(1) >= 0.02) & (np.arange(len(q)) > begin))
        if len(lift):
            result.append([int(lift[0]), "lift"])
    return result


def live(path, root):
    meta = json.loads(path.read_text())
    if not meta["expert_success"] or meta["suite"] != "demo_clean":
        raise ValueError(path)
    f = path.with_suffix(".npz")
    if hashlib.sha256(f.read_bytes()).hexdigest() != meta["trace_sha256"]:
        raise ValueError("Changed expert trajectory")
    task, seed = meta["task"], meta["seed"]
    name = f"{task}_{seed}.npy"
    with np.load(f) as z:
        rows = windows(z["rgb"], z["q"], z["action"])
        ev = events(z["q"], z["dz"])
    np.save(root / name, rows, allow_pickle=False)
    return dict(
        task=task,
        id=f"episode_{seed:07}",
        source="demo",
        size=len(rows),
        events=ev,
        split=path.parents[2].name,
        file=name,
        sentence=meta["instruction"],
        trace_sha256=meta["trace_sha256"],
        path=str(f.resolve()),
        backend="robotwin",
    )


def index(root, scenes, device, dense=None, data=None):
    root.mkdir(exist_ok=True, parents=True)
    data = root if data is None else data
    episodes = json.loads((data / "lerobot.json").read_text())
    for ep in episodes:
        ep["file"] = str((data / ep["file"]).resolve())
        rows = np.load(root / ep["file"], mmap_mode="r")
        ep["events"] = events(rows["q"])
    tasks = sorted(set(e["task"] for e in episodes))
    for split in ("train", "val"):
        selected = list((scenes / split).glob("*/*/expert.json"))
        if dense is not None:
            selected.extend(
                p.with_name("expert.json")
                for p in (dense / split).glob("*/*/reset.json")
            )
        for path in sorted(selected):
            e = live(path, root)
            if e["task"] not in tasks:
                raise ValueError("Live task not in the offline task list")
            episodes.append(e)
    if len({(e["task"], e["id"]) for e in episodes}) != len(episodes):
        raise ValueError("Duplicate scene across splits")
    sentences = []
    for ep in episodes:
        sentence = ep.pop("sentence")
        if sentence not in sentences:
            sentences.append(sentence)
        ep["text"] = sentences.index(sentence)
    train_stats = stats(root, episodes)
    metadata = dict(
        benchmark="robotwin2",
        tasks=tasks,
        holdout=[],
        sentences=sentences,
        episodes=episodes,
        horizon=24,
        stride=1,
        stats=train_stats,
    )
    tokens = embed(sentences, device=device, batch_size=48)
    save_file({"tokens": tokens}, root / "instruction.safetensors")
    save(root / "semantic.json", metadata)
    print(
        "Index",
        len(episodes),
        "episodes",
        len(sentences),
        "instructions",
        sum(e["size"] for e in episodes if e["split"] == "train"),
        "training starts",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--dense", type=Path)
    p.add_argument("--data", type=Path, help="Existing LeRobot window cache")
    args = p.parse_args()
    index(args.base, args.scenes, "cuda", args.dense, args.data)
