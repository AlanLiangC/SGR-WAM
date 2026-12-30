"""Score logged command prefixes before opening the cross-replay outcome files."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from ..large.vision import compact, encode, load_encoder, unpack
from .data import action_delta
from .model import BLOCKS, PERIOD, Binding, direction, project

DEV = ("release", "cool", "short")
SEEDS = (17, 71)


def read(path):
    return json.loads(path.read_text())


def sha(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def inputs(source, root, tasks):
    scenes, images, states, commands, names, expected = [], [], [], [], [], []
    for subset, split in (("cross", "clean"), ("dev", "dev")):
        files = sorted((source / "scenes" / split).glob("*/*/scene.json"))
        if len(files) != (200 if subset == "cross" else 76):
            raise ValueError("Missing layouts")
        for file in files:
            scene = read(file)
            t, s = scene["task"], scene["start"]
            view = np.load(root / subset / t / str(s) / "rgb.npy")
            with np.load(file.parent / "initial.npz") as data:
                q = data["q"]
            if sha(view) != scene["rgb"] or sha(q) != scene["initial"]["q"]:
                raise ValueError("Inconsistent initial state")
            ids = (
                [("release", 1270000 + 100 * i) for i in range(4)]
                if subset == "cross"
                else [(tag, s) for tag in DEV]
            )
            traces = []
            for tag, c in ids:
                path = source / "eval" / tag / split / "normal" / f"{t}-{c}.npy"
                cmd = np.load(path)
                if len(cmd) < BLOCKS * PERIOD or cmd.shape[1:] != (14,):
                    raise ValueError("Short trace")
                traces.append(cmd[PERIOD - 1 : BLOCKS * PERIOD : PERIOD])
            if subset == "dev":
                traces.append(
                    traces[-1]
                )  # Rectangular storage. Removed before scoring metrics.
            images.append(view)
            states.append(q)
            commands.append(traces)
            scenes.append((subset, t, s))
            names.append(tasks.index(t))
            expected.append((t, scene["rgb"]))
    if len(set(map(sha, states))) != 1 or len(set(expected)) != len(expected):
        raise ValueError("Need common joints and distinct views within each task")
    return (
        scenes,
        images,
        torch.tensor(np.stack(states)),
        torch.tensor(np.stack(commands)),
        torch.tensor(names),
    )


@torch.no_grad()
def views(root, rgb, device):
    path = root / "views.safetensors"
    key = torch.tensor(
        list(hashlib.sha256("".join(map(sha, rgb)).encode()).digest()),
        dtype=torch.uint8,
    )
    if path.exists():
        old = load_file(path)
        if not torch.equal(old["key"], key):
            raise ValueError("Stale view cache")
        return old["features"].to(device).float()
    encoder = load_encoder(device)
    z = torch.cat(
        [
            project(unpack(compact(encode(encoder, rgb[i : i + 8]))))
            for i in range(0, len(rgb), 8)
        ]
    )
    save_file({"features": z.cpu(), "key": key}, path)
    return z.float()


@torch.no_grad()
def score(folder, norm, view, q, u, names):
    cfg = read(folder / "done.json")
    model = Binding(cfg["variant"])
    model.load_state_dict(load_file(folder / "model.safetensors"))
    model.eval().to(q.device)
    _v, p, pred = model.policy(
        view, norm["text"][names], (q - norm["mean"]) / norm["std"]
    )
    delta = action_delta(
        q.repeat_interleave(u.size(1), 0), u.flatten(0, 1), norm["scale"]
    )
    dist = -(delta.view(len(pred), -1, pred.size(1)) - pred[:, None]).square().mean(-1)
    if model.match:
        act = direction(model.action(delta)).view(len(pred), -1, p.size(1))
        cos = (act * direction(p)[:, None]).sum(2)
    else:
        cos = dist
    if not torch.isfinite(cos).all():
        raise ValueError("Nonfinite scores")
    return cos.cpu().numpy(), dist.cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/binding"))
    parser.add_argument("--source", type=Path, default=Path("runs/generalization"))
    args = parser.parse_args()
    device = "cuda"
    root = args.root
    index = Path("cache/rt50/index.json")
    signature = hashlib.sha256(index.read_bytes()).hexdigest()
    rows, images, q, u, task = inputs(args.source, root, read(index)["tasks"])
    view = views(root, images, device)
    results = {}
    for selection, folder, kinds in (
        ("mse", root, ("direct", "dynamics", "match", "joint")),
        ("retrieval", root / "retrieval", ("direct", "mixed", "match", "joint")),
    ):
        norm = load_file(folder / "normalization.safetensors", device=device)
        for kind in kinds:
            scores, decoded = [], []
            for seed in SEEDS:
                path = folder / "models" / f"{kind}-{seed}"
                meta = read(path / "done.json")
                if (meta["variant"], meta["seed"], meta["index"]) != (
                    kind,
                    seed,
                    signature,
                ):
                    raise ValueError("Unmatched model")
                x, y = score(
                    path, norm, view, q.to(device), u.to(device), task.to(device)
                )
                scores.append(x)
                decoded.append(y)
                results[f"{selection}/{kind}/{seed}"] = x
            results[f"{selection}/{kind}"] = np.mean(scores, 0)
            if kind not in ("direct", "dynamics"):
                results[f"{selection}/{kind}/decoded"] = np.mean(decoded, 0)
    np.savez(root / "scores.npz", scenes=np.array(rows), **results)
    print("Scored", len(rows), "layouts with", len(results), "readouts")


if __name__ == "__main__":
    main()
