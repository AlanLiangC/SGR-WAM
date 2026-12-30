"""Infer the demonstrated skill from the instruction without simulator task names."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from ..large.prepare import SHAPE, latent_file, latent_root
from .language import pooled


def read(p):
    return json.loads(p.read_text())


class Intent:
    def __init__(self, path):
        data = load_file(path, device="cpu")
        self.mean = data["mean"]
        self.w = data["weights"]
        self.vision = data["vision"]
        self.center = data["center"]
        self.tasks = read(Path("cache/rt50/index.json"))["tasks"]

    def __call__(self, ctx, frame=None):
        v = pooled(ctx.cpu())
        logits = (v - self.mean) @ self.w
        if frame is not None:
            logits = logits + (visual(frame.cpu())[0] - self.center) @ self.vision
        best, index = logits.topk(2)
        return self.tasks[int(index[0])], float(best[0] - best[1])


def visual(x):
    return F.avg_pool2d(x[:, :, :16].float(), 2).flatten(1)


def ridge(x, y):
    mean = x.mean(0)
    x = x - mean
    gram = x.T @ x
    gram.diagonal().add_(gram.diagonal().mean() * 0.05)
    weights = torch.cholesky_solve(x.T @ y, torch.linalg.cholesky(gram)).contiguous()
    return mean, weights


def train(root):
    data = read(Path("cache/rt50/index.json"))
    text = load_file("cache/generalization/language.safetensors")["language"].float()
    labels = {}
    for e in data["episodes"]:
        if e["id"] % 20 != 19:
            for j in e["text"]:
                labels.setdefault(j, set()).add(data["tasks"].index(e["task"]))
    y = torch.zeros(len(labels), len(data["tasks"]))
    for i, items in enumerate(labels.values()):
        y[i, list(items)] = 1 / len(items)
    x = text[list(labels)]
    mean, weights = ridge(x, y)
    print(
        "Instructions",
        len(y),
        "accuracy",
        float((((x - mean) @ weights).argmax(1) == y.argmax(1)).float().mean()),
    )
    base = latent_root()
    items = [e for e in data["episodes"] if e["id"] % 20 != 19]

    def first(e):
        with latent_file(base, e["id"]).open("rb") as f:
            raw = f.read(2 * int(np.prod(SHAPE)))
        return np.frombuffer(raw, np.uint16).reshape(SHAPE)

    rows = []
    with ThreadPoolExecutor(16) as pool:
        for i in range(0, len(items), 512):
            batch = np.stack(list(pool.map(first, items[i : i + 512])))
            image = torch.from_numpy(batch).view(torch.bfloat16)
            rows.append(visual(image))
    y = F.one_hot(
        torch.tensor([data["tasks"].index(e["task"]) for e in items]), 50
    ).float()
    center, vision = ridge(torch.cat(rows), y)
    save_file(
        {"weights": weights, "mean": mean, "vision": vision, "center": center},
        root / "intent.safetensors",
    )


def evaluate(root):
    from .foundation import Text
    from .support import archives

    intent = Intent(root / "intent.safetensors")
    text = Text()
    images = {}
    for name, parts in (
        ("binding", ["generalization/scenes/clean", "generalization/scenes/dev"]),
        ("generation", ["generation/scenes/generation"]),
    ):
        views = load_file(Path("runs") / name / "views.safetensors")["features"]
        sources = [
            p
            for part in parts
            for p in sorted((Path("runs") / part).glob("*/*/scene.json"))
        ]
        if len(sources) != len(views):
            raise ValueError("Missing images")
        for p, v in zip(sources, views, strict=True):
            images[read(p)["rgb"]] = v[None]
    rows = []
    for base, p in archives():
        ref = read(p)
        ctx = text(ref["instruction"])
        label, _ = intent(ctx)
        task, margin = intent(ctx, images.get(ref["rgb"]))
        rows.append(
            {
                "task": ref["task"],
                "start": ref["start"],
                "inferred": task,
                "margin": margin,
                "text": label,
                "image": ref["rgb"] in images,
            }
        )
    (root / "intent.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )
    print("Development", sum(r["task"] == r["inferred"] for r in rows), len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/branch"))
    args = p.parse_args()
    torch.set_num_threads(16)
    train(args.root)
    torch.set_num_threads(1)
    evaluate(args.root)
