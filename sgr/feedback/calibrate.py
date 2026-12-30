"""Measure teacher-forced command residuals with the released policy on demonstrations."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ..large.prepare import SHAPE, latent_file, latent_root
from .foundation import Prior
from .scenes import read


def training(meta, n):
    rng = np.random.default_rng(84)
    groups = {name: [] for name in meta["tasks"]}
    for e in meta["episodes"]:
        if e["id"] % 20 != 19:
            groups[e["task"]].append(e)
    return [
        e
        for choices in groups.values()
        for e in rng.choice(choices, size=n, replace=False)
    ]


@torch.inference_mode()
def probe(args):
    cache = Path("cache/rt50")
    meta = read(cache / "index.json")
    items = training(meta, args.examples)
    root = latent_root()
    prior = Prior()
    model = prior.model
    q = np.load(cache / "controls.npy", mmap_mode="r")
    times = [0, 24, 48, 72, 96]

    def load(e):
        raw = latent_file(root, e["id"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != e["sha256"]:
            raise ValueError("Corrupt scene")
        x = torch.from_numpy(
            np.frombuffer(raw, np.uint16).reshape(-1, *SHAPE).copy()
        ).view(torch.bfloat16)
        return x, prior.text(meta["sentences"][e["text"][0]])

    out = []
    seeds = [
        torch.randn(1, 32, 14, generator=torch.Generator().manual_seed(t)).to(
            "cuda", torch.bfloat16
        )
        for t in times
    ]
    with ThreadPoolExecutor(4) as pool:
        for i, (e, (images, ctx)) in enumerate(
            zip(items, pool.map(load, items), strict=True)
        ):
            for j, t in enumerate(times):
                if t >= e["frames"]:
                    continue
                actual = q[e["start"] + t // 8]
                z = images[t // 8][None, :, None].to("cuda")
                state = torch.tensor(
                    model.codec.normalize(actual[:14]),
                    device="cuda",
                    dtype=torch.bfloat16,
                )
                pred = model.denoise(
                    z, state[None], ctx[None].to("cuda", torch.bfloat16), seeds[j]
                )
                command = model.codec.decode(pred[0, :24].float().cpu().numpy())
                out.append(
                    (
                        e["id"],
                        t,
                        int(actual[-2]),
                        actual[:14],
                        actual[14:-2].reshape(24, 14),
                        command,
                    )
                )
            if i % 25 == 0:
                print("Sampled", i + 1, "of", len(items), flush=True)
    np.savez(
        args.out,
        **dict(
            zip(
                ("ids", "t", "valid", "q", "ref", "pred"),
                map(np.stack, zip(*out)),
                strict=True,
            )
        ),
    )
    print("Saved", len(out), "blocks", flush=True)


def residuals(file):
    with np.load(file) as d:
        for t in np.unique(d["t"]):
            ix = (d["t"] == t) & (d["valid"] == 24)
            a, b = d["ref"][ix], d["pred"][ix]
            diff = b - a
            diff = np.arctan2(np.sin(diff), np.cos(diff))
            close = (a[:, :, 6::7] > 0.05) & (a[:, :, 6::7] < 0.95)
            for j in range(2):
                y = diff[..., 7 * j : 7 * j + 6]
                mask = close[..., j]
                moving = np.ptp(a[..., 7 * j : 7 * j + 6], axis=1).max(1) > 0.2
                print(
                    t,
                    j,
                    len(a),
                    int(moving.sum()),
                    int(mask.sum()),
                    "median",
                    np.round(np.median(y, (0, 1)), 4),
                    "active",
                    np.round(np.median(y[moving], (0, 1)), 4),
                    "closing",
                    np.round(np.median(y[mask], 0), 4) if mask.any() else "-",
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/field/residuals.npz"))
    p.add_argument("--examples", type=int, default=6)
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    if not a.report:
        probe(a)
    residuals(a.out)
