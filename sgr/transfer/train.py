"""Adapt the intervention path, retaining the frozen full-corpus policy on nominal inputs."""

import argparse
import json
import math
import os
from pathlib import Path
import time

import torch
from safetensors.torch import save_file

from ..flow import RollingBuffer
from ..gpu import Memory, check_memory
from ..large.data import read_latents, schedule
from ..large.train import digest, write
from .bank import prepare, text_bank
from .model import Correction


def memory(m):
    total, used = m.read()
    return check_memory(
        [
            [
                m.index,
                total,
                used,
                torch.cuda.memory_allocated(),
                torch.cuda.max_memory_allocated(),
            ]
        ],
        50,
    )[0]


@torch.inference_mode()
def evaluate(model, dev, ordinary):
    model.eval()
    text = dev["text"].repeat_interleave(2, 0)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h, p = model.observe(dev["z"].flatten(0, 1), text)
        pos, neg = p.sigmoid().view(-1, 2).unbind(1)
        q = dev["q"]
        flow = RollingBuffer(model, torch.Generator(device="cuda").manual_seed(0), 0.25)
        a = q[:, None] + flow.update(model.context(h[1::2], q), q) * model.scale
        plain = model.observe(
            ordinary, torch.zeros((len(ordinary), 1024), device="cuda")
        )[1].sigmoid()
    joint = (pos < 0.5) & (neg >= 0.5)
    brier = ((1 - neg).square() + pos.square()).mean() / 2
    risk = plain.square().mean()
    score = float(
        brier + risk + (~joint).float().mean() + (0.5 * (plain > 0.5).float().mean())
    )
    model.train()
    return dict(
        score=score,
        correct=int(joint.sum()),
        pairs=len(pos),
        brier=float(brier),
        false_positive=int((plain > 0.5).sum()),
        ordinary=len(plain),
        normal_p=pos.tolist(),
        miss_p=neg.tolist(),
        first_grippers=a[:, 0, 6::7].tolist(),
    )


def train(a):
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    root = a.root
    dest = root / a.name
    if (dest / "best.json").exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True, exist_ok=True)
    info = json.loads((a.base / "policy.json").read_text())
    if (
        info["weights_sha256"] != digest(a.base / "policy.safetensors")
        or info["index"] != digest(a.cache / "index.json")
        or info["native"] != digest(a.cache / "native.safetensors")
    ):
        raise ValueError("Base/cache digest mismatch")
    index = json.loads((a.cache / "index.json").read_text())
    mem = Memory(torch.device("cuda:0"))
    print("Preparing", a.mode, flush=True)
    data, dev, valid, other, names, blocked, extra = prepare(
        a.cache,
        root,
        a.mode,
        a.holdout,
        a.continuation,
        json.loads(a.manifest.read_text()) if a.manifest else None,
    )
    print("Training pairs", names, flush=True)
    language = a.mode in ("bound", "swapped")
    if language:
        tokens, indices, alts = text_bank(a.cache, index, blocked)
    n = index["n"]
    print("Loading", n, "demonstration windows", flush=True)
    bank = read_latents(index["episodes"], torch.device("cuda:0"), n, 0, decoded=True)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.manual_seed(a.seed)
    net = (
        Correction(info["stats"], language, extra is not None)
        .cuda()
        .to(memory_format=torch.channels_last)
    )
    lr = torch.tensor(a.lr, device="cuda")
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=lr,
        weight_decay=0.01,
        betas=(0.9, 0.95),
        fused=True,
        capturable=True,
    )
    setup = dict(
        mode=a.mode,
        holdout=a.holdout,
        base=os.path.relpath(a.base, dest / "epoch-01"),
        base_digest=info["weights_sha256"],
        train_pairs=names,
        anchor_windows=n,
        captions=len(alts) if language else 0,
        seed=a.seed,
        lr=a.lr,
        batch=a.batch,
        balanced=a.paired,
        continuation=a.continuation,
        follow_windows=len(extra["q"]) if extra else 0,
        trainable=sum(p.numel() for p in net.parameters()),
    )
    setup["memory"] = memory(mem)
    print("Resident", setup["memory"], flush=True)
    write(dest / "settings.json", setup)
    slot = torch.empty(a.batch, dtype=torch.long, device="cuda")
    sums = torch.zeros(3, device="cuda")

    def iteration():
        opt.zero_grad(set_to_none=True)

        def choose(size):
            return torch.randint(size, (a.paired,), device="cuda")

        ids = choose(len(data["q"]))
        opened = other[choose(len(other))]
        cap = tokens[indices[slot]] if language else None
        text = data["text"][ids]
        if language:
            alt = alts[choose(len(alts))]
            if a.mode == "swapped":
                text = alt
        follow = None
        if extra is not None:
            sample = choose(len(extra["q"]))
            follow = {k: v[sample] for k, v in extra.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            loss, metrics = net(
                bank.index_select(0, slot),
                cap,
                data["z"][ids],
                opened,
                text,
                data["q"][ids],
                data["u"][ids],
                follow,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sums.add_(metrics)

    graph = None
    best = math.inf
    stale = 0
    step = 0
    for epoch in range(1, a.max_epochs + 1):
        sums.zero_()
        begin = time.monotonic()
        order = schedule(n, 1, a.batch, a.seed, epoch)[:, 0].cuda()
        for ids in order:
            slot.copy_(ids)
            step += 1
            if step <= 6:
                iteration()
            else:
                if graph is None:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                        iteration()
                graph.replay()
        guard, flow, fp = (sums / len(order)).tolist()
        metrics = evaluate(net, dev, valid)
        report = dict(
            epoch=epoch,
            step=step,
            seconds=time.monotonic() - begin,
            guard=guard,
            flow=flow,
            fp=fp,
            lr=float(lr),
            memory=memory(mem),
            **metrics,
        )
        path = dest / f"epoch-{epoch:02}"
        path.mkdir(exist_ok=True)
        weight = path / "policy.safetensors"
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()},
            weight,
        )
        metadata = dict(
            info,
            format="sgr-rt50-v2",
            adaptation=setup,
            adapt_epoch=epoch,
            adapt_steps=step,
            parameters=info["parameters"] + setup["trainable"],
            validation=report,
            weights_sha256=digest(weight),
        )
        write(path / "policy.json", metadata)
        print(
            "Epoch",
            epoch,
            "secs",
            round(report["seconds"], 2),
            "loss",
            guard,
            flow,
            "correct",
            metrics["correct"],
            "fp",
            metrics["false_positive"],
            "score",
            metrics["score"],
            flush=True,
        )
        score = metrics["score"]
        stale = 0 if score < best * 0.99 else stale + 1
        if score < best:
            best = score
            write(dest / "best.json", dict(path=path.name, **report))
        if stale == 1:
            lr.mul_(0.4)
        if epoch >= a.min_epochs and stale >= 2:
            break
    write(
        dest / "done.json",
        dict(epochs=epoch, steps=step, reason="plateau" if stale >= 2 else "limit"),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/transfer"))
    p.add_argument("--cache", type=Path, default=Path("cache/rt50"))
    p.add_argument(
        "--base", type=Path, default=Path("runs/rt50/checkpoints/epoch-0057")
    )
    p.add_argument(
        "--mode", choices=["bound", "swapped", "pilot", "visual"], default="visual"
    )
    p.add_argument("--holdout", default="pick_diverse_bottles")
    p.add_argument(
        "--manifest", type=Path, help="Pin train/dev pair membership and order"
    )
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=483)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--paired", type=int, default=48)
    p.add_argument("--continuation", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.00035)
    p.add_argument("--min-epochs", type=int, default=3)
    p.add_argument("--max-epochs", type=int, default=7)
    a = p.parse_args()
    if (
        a.continuation < 0
        or a.continuation % 8
        or (a.mode != "visual" and a.continuation)
        or a.min_epochs < 1
        or a.max_epochs < a.min_epochs
    ):
        p.error(
            "Use full 8-step blocks for visual continuation and a valid epoch range"
        )
    torch.set_num_threads(4)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(a)


if __name__ == "__main__":
    main()
