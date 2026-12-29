"""Recorded-action fit across the fifty training tasks. Never used to select weights."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from ..flow import RollingBuffer
from .model import Config, LargeWAM
from .prepare import SHAPE, latent_file, latent_root
from .text import signature
from .vision import compact, unpack


def examples(base, meta):
    # Deterministic: one complete recording per task, with its original observations.
    samples = {}
    for ep in meta["episodes"]:
        samples.setdefault(ep["task"], ep)
    eps = [samples[name] for name in meta["tasks"]]
    table = np.load(base / "controls.npy", mmap_mode="r")
    frames, actions, starts, texts = [], [], [], {}
    size = 0
    for e in eps:
        buf = latent_file(latent_root(), e["id"]).read_bytes()
        if hashlib.sha256(buf).hexdigest() != e["sha256"]:
            raise ValueError("Changed observation cache")
        frames.append(np.frombuffer(buf, np.uint16).reshape(e["n"], *SHAPE))
        actions.append(table[e["start"] : e["start"] + e["n"]])
        starts.append(size)
        size += e["n"]
    wanted = [e["text"][0] for e in eps]
    for path in sorted(base.glob("text-*.safetensors")):
        with safe_open(path, framework="pt") as f:
            start = int(f.metadata()["start"])
            tokens = f.get_slice("tokens")
            end = start + tokens.get_shape()[0]
            if signature(meta["sentences"][start:end]) != f.metadata()["digest"]:
                raise ValueError("Changed language cache")
            for i in wanted:
                if start <= i < end:
                    texts[i] = tokens[i - start : i - start + 1]
    features = torch.from_numpy(np.concatenate(frames)).view(torch.bfloat16).cuda()
    return (
        eps,
        torch.tensor(starts, device="cuda"),
        unpack(compact(features)),
        torch.from_numpy(np.concatenate(actions)).cuda(),
        torch.cat([texts[i] for i in wanted]).cuda(),
    )


@torch.inference_mode()
def score(net, scale, eps, starts, frames, actions, text):
    lengths = torch.tensor([e["n"] for e in eps], device=frames.device)
    flow = RollingBuffer(
        net, torch.Generator(device=frames.device).manual_seed(1103), scale
    )
    k = torch.zeros_like(starts)
    ix = torch.arange(len(eps), device=frames.device)
    total = actions.new_zeros(len(eps), 14)
    ticks = torch.arange(8, device=frames.device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        goals = net.instruction(text).goals
        for t in range(max(e["n"] for e in eps)):
            pos = starts + torch.minimum(lengths - 1, torch.full_like(lengths, t))
            row = actions[pos]
            q = row[:, :14]
            active = goals[ix, k]
            z = net.bottleneck(frames[pos], active)
            p = net.progress(z, active).sigmoid()
            k = (k + (p > net.cfg.threshold)).clamp_max(net.cfg.slots - 1)
            ctx = net.context(z, goals[ix, k], q, p)
            pred = net.decode(q, flow.update(ctx, q))
            mask = (t < lengths[:, None]) & (ticks[None] < row[:, 350:351])
            truth = row[:, 14:126].reshape(-1, 8, 14)
            total += ((pred - truth).abs() * mask[:, :, None]).sum(1)
    avg = (
        total / torch.tensor([e["frames"] for e in eps], device=frames.device)[:, None]
    )
    arm = avg.reshape(-1, 2, 7)[:, :, :6].mean((1, 2)).tolist()
    grip = avg[:, 6::7].mean(1).tolist()
    return [
        dict(task=e["task"], episode=e["id"], frames=e["frames"], arm_rad=a, jaw=g)
        for e, a, g in zip(eps, arm, grip, strict=True)
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path("cache/rt50"))
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    info = json.loads((a.model / "policy.json").read_text())
    index = (a.base / "index.json").read_bytes()
    if hashlib.sha256(index).hexdigest() != info["index"]:
        raise ValueError("Changed corpus")
    meta = json.loads(index)
    with (a.model / "policy.safetensors").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != info["weights_sha256"]:
            raise ValueError("Changed model")
    net = LargeWAM(Config(**info["config"]), info["stats"])
    net.load_state_dict(load_file(a.model / "policy.safetensors"))
    records = score(net.eval().cuda(), info["noise_scale"], *examples(a.base, meta))
    report = dict(
        epoch=info["epoch"],
        step=info["step"],
        weights=info["weights_sha256"],
        count=len(records),
        arm_rad=sum(r["arm_rad"] for r in records) / len(records),
        jaw=sum(r["jaw"] for r in records) / len(records),
    )
    print(report, flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    tmp = a.out / (a.model.name + ".partial")
    tmp.write_text(
        json.dumps(dict(report, tasks=records), indent=2, allow_nan=False) + "\n"
    )
    tmp.replace(tmp.with_suffix(".json"))


if __name__ == "__main__":
    main()
