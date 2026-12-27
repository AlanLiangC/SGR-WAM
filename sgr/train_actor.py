"""Train only the planar action proposal. The wrist model is fit independently."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from .actor import ContactActor


def read(source):
    for path in sorted(source.glob("anchors_*.npz")):
        with np.load(path) as d:
            yield d["rgb"], d["target"], d["gap"], d["ids"]


def load(source):
    batches = list(read(source))
    if not batches:
        raise ValueError(f"No randomized contact examples in {source}")
    rgb, target, gap, ids = (np.concatenate(c) for c in zip(*batches, strict=True))
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Repeated contact examples")
    if not rgb.any((1, 2, 3)).all() or not np.isfinite(target).all():
        raise ValueError("Blank frame or invalid target")
    return rgb, target, gap, ids


@torch.no_grad()
def evaluate(net, x, y):
    net.eval()
    pred = torch.cat([net(a) for a in x.split(32)])
    err = (pred - y).abs()
    xy = err[:, :, :2].norm(dim=-1) * 1000
    angle = (
        (torch.remainder(pred[:, :, 2] - y[:, :, 2] + torch.pi, 2 * torch.pi) - torch.pi)
        .abs()
        .rad2deg()
    )
    return torch.cat((xy, angle), 1).cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=Path("runs/contact8"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=4800)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    t = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    rgb, target, gap, ids = load(args.source)
    usable = gap < 0.003
    # Keep each render slot and its temporal history in one split. Validation
    # on full resets uses an additional independent set of scenes.
    with np.load(next(args.source.glob("anchors_*.npz"))) as first:
        slots = len(first["ids"])
    validation_slots = list(range(3, slots, 4))
    heldout = np.isin(ids % slots, validation_slots)
    train = ~heldout & usable
    validation = heldout & usable
    if not train.any() or not validation.any():
        p.error("Expected separate training and validation render slots")
    device = torch.device("cuda")
    x = torch.as_tensor(rgb[train], device=device)
    y = torch.as_tensor(target[train], device=device)
    vx = torch.as_tensor(rgb[validation], device=device)
    vy = torch.as_tensor(target[validation], device=device)
    net = ContactActor().to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, fused=True)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=0.0001)
    print("train", len(x), "validation", len(vx), "unstable", len(ids) - int(usable.sum()))
    for step in range(1, args.steps + 1):
        net.train()
        ii = torch.randint(0, len(x), (32,), device=device)
        with torch.autocast("cuda", torch.bfloat16):
            loss = net.loss(x[ii], y[ii])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        lr.step()
        if step % 200 == 0 or step == args.steps:
            err = evaluate(net, vx, vy)
            values = np.percentile(err, [50, 90, 99], axis=0)
            print(
                "step",
                step,
                float(loss),
                np.round(values, 3),
                round(time.monotonic() - t, 1),
                flush=True,
            )
    save_file(
        {k: v.cpu().contiguous() for k, v in net.state_dict().items()}, args.out / "actor.safetensors"
    )
    stats = dict(
        seed=args.seed,
        steps=args.steps,
        parameters=sum(p.numel() for p in net.parameters()),
        validation_slots=validation_slots,
        slots=slots,
        first=int(ids.min()),
        last=int(ids.max()),
        train=len(x),
        validation=len(vx),
        unstable=int((~usable).sum()),
        columns=["pick_mm", "place_mm", "pick_deg", "place_deg"],
        quantiles=[50, 90, 99],
        errors=values.tolist(),
    )
    (args.out / "actor.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
