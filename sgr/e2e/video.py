"""Encode each overlapping nine-frame clip causally. Never splice independent VAE codes."""

import argparse
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from ..large.prepare import SHAPE, latent_file, latent_root
from ..large.vision import load_encoder, weights
from . import CACHE, INDEX, digest, read, write

CLIPS = CACHE / "video"
CHUNK = 50
FORMAT = "rt-9x4-wan22-bf16-v1"


def times(frames):
    # Prefer the final real decimated view over a cross-episode frame at the tail.
    t = 8 * np.arange((frames + 7) // 8)
    return np.minimum(t[:, None] // 4 + np.arange(9), (frames - 1) // 4)


def decode(ep):
    from nomoswam.semantic.rt_wam_data import rgb

    rgb4 = rgb(
        {"bench": "robotwin", "suite": "", "id": ep["id"], "length": ep["frames"]}, 4
    )
    old = latent_file(latent_root(), ep["id"]).read_bytes()
    if hashlib.sha256(old).hexdigest() != ep["sha256"]:
        raise ValueError(f"Changed reference clip {ep['id']}")
    first = np.frombuffer(old, np.uint16).reshape(ep["n"], *SHAPE)
    if len(rgb4) != (ep["frames"] + 3) // 4:
        raise ValueError("Mismatched camera stream")
    return rgb4, first


def chunks(meta):
    eps = meta["episodes"]
    for i in range(0, len(eps), CHUNK):
        yield i // CHUNK, eps[i : i + CHUNK]


def paths(i):
    return tuple(CLIPS / f"part-{i:04}.{ext}" for ext in ("npy", "json"))


def verify(i, eps, data_key, full=True):
    data, manifest = paths(i)
    r = read(manifest)
    if (
        r["start"] != eps[0]["start"]
        or r["count"] != sum(ep["n"] for ep in eps)
        or r["key"] != data_key
        or r["format"] != FORMAT
        or not r["finite"]
        or data.stat().st_size != r["bytes"]
        or full
        and digest(data) != r["sha"]
    ):
        raise ValueError(f"Invalid video shard {i}")
    return r


@torch.inference_mode()
def encode(encoder, jobs, batch):
    total = sum(ep["n"] for ep, _ in jobs)
    # Archive the full causal clip. Its first temporal slice sees the current
    # image alone. Check it against the earlier independent image bank.
    y = np.empty((total, 48, 3, 24, 20), dtype=np.uint16)
    order, ref = [], []
    pos = 0
    worst, mae = 0.0, 0.0

    def run():
        nonlocal pos, worst, mae
        rgb = np.stack(order)
        x = torch.from_numpy(rgb).to("cuda").permute(0, 4, 1, 2, 3).contiguous()
        x = x.to(torch.bfloat16) * (2 / 255) - 1
        z = encoder.model.encode(x, encoder.scale)
        if z.shape != (len(order), 48, 3, 24, 20) or z.dtype != torch.bfloat16:
            raise ValueError("Unexpected video encoding layout")
        gold = torch.from_numpy(np.stack(ref)).view(torch.bfloat16).to("cuda")
        err = (z[:, :, 0].float() - gold.float()).abs().mean((1, 2, 3))
        if not torch.isfinite(z).all() or not torch.isfinite(err).all():
            raise ValueError("Non-finite video")
        # Independent BF16 kernels at different batch sizes can differ around
        # high-contrast edges. Check causality bitwise at the *same* batch size,
        # and check alignment with the archived z0 separately.
        one = encoder.model.encode(x[:, :, :1].contiguous(), encoder.scale)
        if not torch.equal(one[:, :, 0], z[:, :, 0]):
            raise ValueError(
                f"First latent changed with future frames in batch {len(z)}"
            )
        agreement = torch.cosine_similarity(
            z[:, :, 0].float().flatten(1), gold.float().flatten(1)
        )
        if agreement.min() < 0.97:
            raise ValueError(f"Changed first-frame reference: cosine {agreement.min()}")
        worst = max(worst, err.max().item())
        mae += err.sum().item()
        y[pos : pos + len(z)] = z.contiguous().view(torch.uint16).cpu().numpy()
        pos += len(z)
        order.clear()
        ref.clear()

    for ep, job in jobs:
        frames, first = job.result()
        for ix, expected in zip(times(ep["frames"]), first, strict=True):
            order.append(frames[ix])
            ref.append(expected)
            if len(order) == batch:
                run()
    if order:
        run()
    if pos != total:
        raise ValueError(
            f"First-frame mismatch. count={pos} worst MAE={worst:.6g} mean={mae / total:.6g}"
        )
    if mae / total > 0.005 or worst > 0.1:
        raise ValueError(f"Anomalous causal encoding: max={worst} mean={mae / total}")
    return y, worst, mae / total


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--probe", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    rank, world = int(os.getenv("RANK", "0")), int(os.getenv("WORLD_SIZE", "1"))
    torch.cuda.set_device(int(os.getenv("LOCAL_RANK", "0")))
    from nomoswam.semantic.rt_wam import SHA, VAE

    if (
        weights().resolve() != VAE.resolve()
        or rank == 0
        and digest(weights()) != SHA[VAE]
    ):
        raise ValueError("Changed Wan encoder weights")
    CLIPS.mkdir(exist_ok=True, parents=True)
    meta = read(INDEX)
    key = digest(INDEX)
    if len(meta["episodes"]) != 27500 or meta["n"] != 771562:
        raise ValueError("Expected the full 50-task index")
    todo = []
    for i, eps in chunks(meta):
        if i % world != rank:
            continue
        if not args.probe and paths(i)[1].exists():
            verify(i, eps, key)
            continue
        todo.append((i, eps))
    if not todo:
        return
    encoder = load_encoder("cuda")
    with ThreadPoolExecutor(args.workers) as pool:

        def queue(seq):
            return [(ep, pool.submit(decode, ep)) for ep in seq]

        if args.probe:
            eps = [
                meta["episodes"][j]
                for j in np.linspace(0, 27499, args.probe, dtype=int)
            ]
            t = time.monotonic()
            y, mx, avg = encode(encoder, queue(eps), args.batch)
            print(
                "probe",
                len(y),
                "max_mae",
                mx,
                "avg_mae",
                avg,
                "windows/s",
                len(y) / (time.monotonic() - t),
                "peak GB",
                torch.cuda.max_memory_allocated() / 1e9,
            )
            return
        jobs = queue(todo[0][1])
        t = time.monotonic()
        done = 0
        for j, (i, eps) in enumerate(todo):
            following = queue(todo[j + 1][1]) if j + 1 < len(todo) else None
            data, manifest = paths(i)
            array, mx, avg = encode(encoder, jobs, args.batch)
            tmp = data.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.save(f, array, allow_pickle=False)
            tmp.replace(data)
            write(
                manifest,
                {
                    "key": key,
                    "format": FORMAT,
                    "start": eps[0]["start"],
                    "count": len(array),
                    "sha": digest(data),
                    "bytes": data.stat().st_size,
                    "finite": True,
                    "max_mae": mx,
                    "mean_mae": avg,
                },
            )
            jobs = following
            done += len(array)
            print(
                f"Video rank={rank} part={i} done={j + 1}/{len(todo)} windows={done} rate={done / (time.monotonic() - t):.2f} max_mae={mx:.6g} GB={torch.cuda.max_memory_allocated() / 1e9:.2f}"
            )


if __name__ == "__main__":
    main()
