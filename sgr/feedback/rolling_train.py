"""Adapt the released action DiT with matched rolling clocks and supervised semantic change."""

import argparse
import copy
import json
import math
import os
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from nomoswam.semantic.effect_train import GradientMean, audit_params
from nomoswam.semantic.rt_wam import Codec, backbone, verify_files
from safetensors.torch import load_file, save_file

from ..gpu import Memory
from ..large.train import digest, write
from . import RELEASE, manifest_hash
from .alignment import Align
from .model import ContactWAM
from .rolling_check import gradient, parity
from .rolling_data import Bank, partition
from .track import Tracks, read


class Graph:
    """Capture model and backward. Reduce only adapter gradients between GPUs."""

    def __init__(self, net, core, teacher, bank, idx):
        self.net, self.core, self.teacher, self.bank = net, core, teacher, bank
        self.idx = idx.clone()
        self.graph = None

    def backward(self):
        self.net.zero_grad(set_to_none=True)
        loss, values = self.net(self.core, self.teacher, self.bank.batch(self.idx))
        loss.backward()
        self.values = values.detach()

    def run(self, idx, capture):
        self.idx.copy_(idx)
        if capture:
            self.net.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.backward()
        if self.graph is not None:
            self.graph.replay()
        else:
            self.backward()
        return self.values


def export(root, meta, cfg, teacher, align, epoch, step, val):
    folder = root / f"epoch-{epoch:02d}"
    folder.mkdir(exist_ok=True)
    state = {
        f"{name}.{k}": v.detach().cpu().contiguous()
        for name, mod in (("teacher", teacher), ("align", align))
        for k, v in mod.state_dict().items()
    }
    path = folder / "policy.safetensors"
    save_file(state, folder / "weights.tmp")
    (folder / "weights.tmp").replace(path)
    row = dict(
        meta,
        format="sgr-feedback-v4",
        rolling=cfg,
        rolling_epoch=epoch,
        teacher_sha256=meta["weights_sha256"],
        weights_sha256=digest(path),
        rolling_validation=val,
        rolling_step=step,
        rolling_parameters=sum(p.numel() for p in align.parameters()),
    )
    write(folder / "policy.json", row)
    return folder.name


def save_state(path, cfg, net, ema, opt, epoch, start, step, tracking):
    out = {
        "config": cfg,
        "model": net.state_dict(),
        "ema": ema.state_dict(),
        "opt": opt.state_dict(),
        "epoch": epoch,
        "start": start,
        "step": step,
        "tracking": tracking,
    }
    torch.save(out, path.with_suffix(".partial"))
    path.with_suffix(".partial").replace(path)


def log(root, key, row):
    with (root / f"{key}.jsonl").open("a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")
    write(root / (key + ".json"), row)


def train(a, rank, device):
    world = dist.get_world_size()
    root, cache, data, folder = a.out, a.cache, a.data, a.model
    monitor = Memory(device)
    index = read(cache / "index.json")
    meta = read(folder / "policy.json")
    if not (
        meta["release"] == RELEASE
        and meta["format"] == "sgr-feedback-v3"
        and meta["weights_sha256"] == digest(folder / "policy.safetensors")
        and meta["data"] == digest(data) == read(data.with_suffix(".json"))["sha256"]
    ):
        raise ValueError("Unverified teacher or calibration data")
    if rank == 0:
        if index["control_sha256"] != digest(cache / "controls.npy"):
            raise ValueError("Unverified controls")
        if not a.resume and (root / "settings.json").exists():
            raise FileExistsError(root)
        if a.resume and (root / "completed.json").exists():
            raise FileExistsError(f"Training already completed in {root}")
        if a.resume and not (root / "resume.pt").is_file():
            raise FileNotFoundError(root / "resume.pt")
        root.mkdir(parents=True, exist_ok=True)
        verify_files()
    dist.barrier()
    if (
        index["n"] != sum(ep["n"] for ep in index["episodes"])
        or len(index["tasks"]) != 50
    ):
        raise ValueError("Expected the complete 50-task corpus")
    shards, sizes = partition(index["episodes"], world)
    per = math.ceil(max(sizes) / a.batch)
    cfg = {
        "seed": a.seed,
        "steps": a.steps,
        "iso": a.iso,
        "effect": a.effect,
        "layers": a.layers,
        "rank": a.rank,
        "policy_lr": a.policy_lr,
        "goals_lr": a.goals_lr,
        "ema": a.ema,
        "gpus": world,
        "batch": a.batch,
        "windows": index["n"],
        "shards": sizes,
        "steps_per_epoch": per,
        "min_epochs": a.min_epochs,
        "max_epochs": a.max_epochs,
        "packed": a.packed,
        "dense_text": world >= 4,
        "release": RELEASE,
        "teacher": manifest_hash(meta),
        "index": digest(cache / "index.json"),
    }
    torch.set_num_threads(1)
    core = backbone(device)
    codec = Codec()
    teacher = ContactWAM(
        meta["stats"], meta["head"], choices=meta.get("choices", False)
    )
    teacher.load_state_dict(load_file(folder / "policy.safetensors"))
    teacher.eval().requires_grad_(False).to(device, memory_format=torch.channels_last)
    torch.manual_seed(a.seed)
    net = Align(core, cfg, codec)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(
        [
            {"params": net.policy.parameters(), "lr": a.policy_lr},
            {"params": net.goals.parameters(), "lr": a.goals_lr},
        ],
        betas=(0.9, 0.99),
        weight_decay=0.01,
        fused=True,
    )
    trainable = {
        k: sum(p.numel() for p in mod.parameters())
        for k, mod in (("adapter", net.policy), ("goals", net.goals))
    }
    checkpoint = root / "resume.pt"
    begin, start, step = 1, 0, 0
    tracking = {"best": 1e20, "anchor": 1e20, "stale": 0}
    if a.resume:
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        if state["config"] != cfg:
            raise ValueError("Changed training schedule")
        net.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["opt"])
        begin, start, step, tracking = (
            state[k] for k in ("epoch", "start", "step", "tracking")
        )
        del state
    if rank == 0:
        print("Configuration", cfg, "trainable", trainable, flush=True)
        if not a.resume:
            write(root / "settings.json", dict(cfg, trainable=trainable))
    audit_params(net)
    t = time.monotonic()
    bank = Bank(
        cache,
        index,
        shards[rank],
        codec,
        device,
        packed=a.packed,
        dense_text=cfg["dense_text"],
    )
    tracks = Tracks(a.root, data, device, codec)
    print(
        "Rank",
        rank,
        "cached",
        bank.n,
        "in",
        round(time.monotonic() - t, 1),
        "s",
        flush=True,
    )
    dist.barrier()
    memory = monitor.report(50)
    if not step:
        if rank == 0:
            print("Memory", memory, flush=True)
        probe = bank.batch(bank.order(bank.n, a.seed)[: min(a.batch, 8)])
        delta = parity(core, probe)
        grads = gradient(core, teacher, net, probe)
        del probe
        release = tracks.measure(core, net, teacher, release=True)
        rolling = tracks.measure(core, net, teacher)
        if rank == 0:
            before = {
                "release": release,
                "rolling": rolling,
                "audit": grads,
                "uniform": delta,
                "memory": memory,
            }
            write(root / "before.json", before)
            print("Before", before, flush=True)
    net.train()
    audit_params(net)
    torch.cuda.empty_cache()
    mean = GradientMean(net)
    running = torch.zeros(6, device=device)
    params, average = list(net.parameters()), list(ema.parameters())
    graph, warm = None, 0
    total = per * a.max_epochs
    ramp = max(1, int(per * 0.05))
    for epoch in range(begin, a.max_epochs + 1):
        indices = bank.order(per * a.batch, a.seed + epoch * world + rank).view(
            per, a.batch
        )
        first = start if epoch == begin else 0
        last = first
        tick = time.monotonic()
        for i in range(first, per):
            step += 1
            warm += 1
            frac = min(1.0, step / ramp)
            decay = 0.25 + 0.75 * (1 + math.cos(math.pi * step / total)) / 2
            lr = frac * decay * (0.5 ** min(2, tracking["stale"]))
            for g, base in zip(
                opt.param_groups, (a.policy_lr, a.goals_lr), strict=True
            ):
                g["lr"] = lr * base
            if graph is None:
                graph = Graph(net, core, teacher, bank, indices[i])
            # Seed independently of the scene and deterministically across restarts.
            torch.cuda.manual_seed(a.seed + step * world + rank)
            values = graph.run(indices[i], warm == 6)
            mean()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
            torch._assert_async(
                norm.isfinite() & values.isfinite().all(), "Non-finite optimization"
            )
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(average, params, 1 - a.ema)
            running[:5].add_(values)
            running[5].add_(norm)
            if warm in (1, 10, 50) or (i + 1) % 200 == 0 or i + 1 == per:
                dist.all_reduce(running, op=dist.ReduceOp.AVG)
                memory = monitor.report(50)
                width = i + 1 - last
                metric = dict(
                    zip(
                        ("loss", "fm", "intent", "goal", "effect", "grad"),
                        (running / width).tolist(),
                        strict=True,
                    )
                )
                if rank == 0:
                    row = dict(
                        epoch=epoch,
                        step=step,
                        batch=i + 1,
                        memory=memory,
                        time=time.time(),
                        lr=lr * a.policy_lr,
                        windows_s=width * a.batch * world / (time.monotonic() - tick),
                        **metric,
                    )
                    log(root, "progress", row)
                    print(
                        f"Step {epoch} {i + 1}/{per} {row['windows_s']:.1f}/s",
                        metric,
                        flush=True,
                    )
                last, tick = i + 1, time.monotonic()
                running.zero_()
            if (i + 1) % 1000 == 0 and i + 1 < per and rank == 0:
                save_state(checkpoint, cfg, net, ema, opt, epoch, i + 1, step, tracking)
        audit_params(net)
        audit_params(ema)
        # The core owns the policy projections, so swap in EMA in place for validation.
        backup = [p.detach().clone() for p in params]
        with torch.no_grad():
            torch._foreach_copy_(params, average)
        val = tracks.measure(core, net, teacher)
        with torch.no_grad():
            torch._foreach_copy_(params, backup)
        del backup
        net.train()
        better = val["score"] < tracking["best"]
        tracking["best"] = min(val["score"], tracking["best"])
        if val["score"] < tracking["anchor"] * 0.995:
            tracking.update(anchor=val["score"], stale=0)
        else:
            tracking["stale"] += 1
        if rank == 0:
            name = export(root, meta, cfg, teacher, ema, epoch, step, val)
            row = dict(
                epoch=epoch, step=step, stale=tracking["stale"], path=name, **val
            )
            log(root, "validation", row)
            if better:
                write(root / "best.json", row)
            save_state(checkpoint, cfg, net, ema, opt, epoch + 1, 0, step, tracking)
            print("EMA validation", row, flush=True)
        dist.barrier()
        if epoch >= a.min_epochs and tracking["stale"] >= 2:
            break
    if rank == 0:
        write(
            root / "completed.json",
            {
                "step": step,
                "best": read(root / "best.json"),
                "time": time.time(),
                "reason": "plateau" if tracking["stale"] >= 2 else "epoch_cap",
            },
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache/rt50"))
    p.add_argument(
        "--data", type=Path, default=Path("cache/feedback/contact.safetensors")
    )
    p.add_argument("--root", type=Path, default=Path("runs/feedback"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--min-epochs", type=int, default=4)
    p.add_argument("--max-epochs", type=int, default=8)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--seed", type=int, default=821)
    p.add_argument("--policy-lr", type=float, default=2.5e-5)
    p.add_argument("--goals-lr", type=float, default=0.0002)
    p.add_argument("--effect", type=float, default=1.0)
    p.add_argument("--iso", type=float, default=0.01)
    p.add_argument("--ema", type=float, default=0.99)
    p.add_argument("--packed", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if not (
        1 <= a.min_epochs <= a.max_epochs
        and 0 < a.ema < 1
        and a.steps >= 1
        and a.batch >= 1
    ):
        p.error("Invalid schedule")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(minutes=20), device_id=device)
    try:
        with torch.cuda.stream(torch.cuda.Stream(device=device)):
            train(a, dist.get_rank(), device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
