"""Full-corpus synchronized SGR-WAM training, scheduled by passes and native validation."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import time
from datetime import timedelta

import torch
import torch.distributed as dist
from safetensors.torch import save_file

from ..gpu import Memory
from .data import Bank, schedule
from .model import LargeWAM, Config
from .validate import measure


@dataclass
class Plateau:
    best: float = 1e20
    anchor: float = 1e20
    stale: int = 0
    cuts: int = 0
    best_epoch: int = 0

    def update(self, epoch, score, minimum):
        if not math.isfinite(score):
            raise ValueError("Nonfinite validation metric")
        if score < self.best:
            self.best, self.best_epoch = score, epoch
        if score < self.anchor * 0.995:
            self.stale = 0
            self.anchor = score
        else:
            self.stale += 1
        if epoch >= 12 and self.stale >= 5 and self.cuts < 3:
            self.cuts += 1
            self.stale = 0
        return epoch >= minimum and self.cuts == 3 and self.stale >= 8


def write(path, payload):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False, default=str) + "\n")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def export(net, root, info, epoch, step, metrics):
    directory = root / "checkpoints" / f"epoch-{epoch:04}"
    directory.mkdir(parents=True, exist_ok=True)
    tmp = directory / "weights.tmp"
    state = {k: t.detach().cpu().contiguous() for k, t in net.state_dict().items()}
    save_file(state, tmp)
    weights = directory / "policy.safetensors"
    tmp.replace(weights)
    policy = dict(
        info,
        format="sgr-rt50-v1",
        epoch=epoch,
        step=step,
        validation=metrics,
        weights_sha256=digest(weights),
    )
    write(directory / "policy.json", policy)
    return str(directory.relative_to(root))


class Update:
    def __init__(self, net, optimizer, bank, demos):
        self.net, self.opt, self.bank = net, optimizer, bank
        self.ids = torch.empty(demos, dtype=torch.long, device=bank.rows.device)
        self.grad = net.scale.new_empty(sum(p.numel() for p in net.parameters()))
        self.metrics = self.grad.new_zeros(6)
        start = 0
        for p in net.parameters():
            p.grad = self.grad[start : start + p.numel()].view_as(p)
            start += p.numel()
        self.graph = None

    def forward(self):
        self.grad.zero_()
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            loss, parts = self.net(*self.bank.batch(self.ids))
        loss.backward()
        reduced = self.grad.bfloat16()
        dist.all_reduce(reduced)
        self.grad.copy_(reduced).div_(dist.get_world_size())
        norm = self.grad.norm()
        torch._assert_async(norm.isfinite() & loss.isfinite(), "Nonfinite update")
        self.grad.mul_((1 / (norm + 1e-6)).clamp(max=1))
        self.opt.step()
        self.metrics[:5].add_(parts)
        self.metrics[5].add_(norm)

    def step(self, ids, iteration):
        self.ids.copy_(ids)
        if iteration <= 5:
            self.forward()
            return
        if self.graph is None:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.forward()
        self.graph.replay()


def run(args):
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    root = args.out
    if not rank:
        root.mkdir(exist_ok=True, parents=True)
        if (root / "settings.json").exists() and not args.resume:
            raise ValueError("Use --resume or select a new experiment directory")
        write(
            root / "progress.json", dict(state="loading", time=time.time(), world=world)
        )
        print("Reading the complete visual bank", flush=True)
    torch.manual_seed(args.seed)
    bank = Bank(args.base, device)
    config = Config(**json.loads(args.config.read_text()))
    net = LargeWAM(config, bank.meta["stats"]).to(device)
    lr = torch.tensor(args.lr, device=device)
    optimizer = torch.optim.AdamW(
        net.parameters(),
        lr=lr,
        weight_decay=0.01,
        fused=True,
        capturable=True,
        betas=(0.9, 0.95),
    )
    demos = args.batch - 8
    per_epoch = math.ceil(bank.n / (demos * world))
    params = sum(p.numel() for p in net.parameters())
    info = dict(
        benchmark="robotwin2",
        tasks=bank.meta["tasks"],
        stats=bank.meta["stats"],
        config=asdict(config),
        parameters=params,
        noise_scale=0.25,
        index=digest(args.base / "index.json"),
        native=digest(args.base / "native.safetensors"),
        episodes=len(bank.meta["episodes"]),
        windows=bank.n,
        frames=bank.meta["frames"],
        physical=len(bank.physical),
        pairs=len(bank.pairs),
        retry_windows=len(bank.retry),
        seed=args.seed,
        world=world,
        batch=args.batch,
        steps_per_epoch=per_epoch,
        min_epochs=args.min_epochs,
        max_epochs=args.max_epochs,
        lr=args.lr,
    )
    start = 0
    plateau = Plateau()
    best = None
    if args.resume:
        saved = torch.load(
            root / "resume.pt", map_location="cpu", weights_only=True, mmap=True
        )
        if saved["info"] != info:
            raise ValueError("Changed corpus, layout or architecture on resume")
        net.load_state_dict(saved["net"])
        optimizer.load_state_dict(saved["optimizer"])
        start = saved["epoch"]
        plateau = Plateau(**saved["plateau"])
        best = saved["best"]
        # map_location loads group hyperparameters on the CPU as well.
        # A captured optimizer must read the updated LR from device memory.
        lr = optimizer.param_groups[0]["lr"].to(device)
        optimizer.param_groups[0]["lr"] = lr
        del saved
        if start >= args.max_epochs:
            raise ValueError("Training already complete")
    update = Update(net, optimizer, bank, demos)
    monitor = Memory(device)
    if not rank:
        write(root / "settings.json", info)
        print(
            "Starting",
            params,
            "trainable parameters",
            per_epoch,
            "updates per pass",
            flush=True,
        )
    dist.barrier()
    first_step = start * per_epoch
    step = first_step
    memory = []
    done = False
    for epoch in range(start + 1, args.max_epochs + 1):
        torch.cuda.manual_seed(args.seed + rank + epoch * world)
        order = (
            schedule(bank.n, world, demos, args.seed, epoch)[:, rank]
            .contiguous()
            .to(device)
        )
        epoch_lr = args.lr * 2 ** (-plateau.cuts)
        net.train()
        torch.cuda.synchronize()
        tic = time.perf_counter()
        last = 0
        for i, ids in enumerate(order, 1):
            step += 1
            rate = epoch_lr * min(step / per_epoch, 1)
            lr.fill_(rate)
            update.step(ids, step - first_step)
            if i != per_epoch and i % 50 and step - first_step not in (1, 10):
                continue
            dist.all_reduce(update.metrics)
            metrics = (update.metrics / (world * (i - last))).tolist()
            update.metrics.zero_()
            memory = monitor.report(50)
            elapsed = time.perf_counter() - tic
            if not rank:
                row = dict(
                    state="training",
                    time=time.time(),
                    step=step,
                    epoch=epoch,
                    batch=i,
                    steps_per_epoch=per_epoch,
                    covered=min(bank.n, i * world * demos),
                    lr=rate,
                    windows_per_second=(i - last) * args.batch * world / elapsed,
                    memory=memory,
                    **dict(
                        zip(
                            ("fm", "intent", "gate", "world", "phase", "grad_norm"),
                            metrics,
                        )
                    ),
                )
                print(
                    "update",
                    step,
                    "epoch",
                    epoch,
                    "FM",
                    round(metrics[0], 6),
                    "windows/s",
                    round(row["windows_per_second"]),
                    "min VRAM",
                    min(x["live_pct"] for x in memory),
                    flush=True,
                )
                write(root / "progress.json", row)
                with (root / "metrics.jsonl").open("a") as f:
                    f.write(json.dumps(row, allow_nan=False) + "\n")
            last = i
            tic = time.perf_counter()
        sync = torch.zeros(2, dtype=torch.long, device=device)
        if not rank:
            validation = measure(net, bank)
            done = plateau.update(epoch, validation["score"], args.min_epochs)
            # Keep the selected model and sparse evaluation checkpoints. Checkpoint
            # paths are immutable so a reader cannot observe mismatched weights.
            if (
                plateau.best_epoch == epoch
                or epoch % 10 == 0
                or done
                or epoch == args.max_epochs
            ):
                path = export(net, root, info, epoch, step, validation)
                if plateau.best_epoch == epoch:
                    best = path
                    write(
                        root / "best.json",
                        dict(path=best, step=step, epoch=epoch, **validation),
                    )
            record = dict(
                epoch=epoch, step=step, **validation, lr=epoch_lr, **asdict(plateau)
            )
            print("valid", json.dumps(record), flush=True)
            tmp = root / "resume.partial"
            torch.save(
                dict(
                    epoch=epoch,
                    net=net.state_dict(),
                    optimizer=optimizer.state_dict(),
                    plateau=asdict(plateau),
                    best=best,
                    info=info,
                ),
                tmp,
            )
            tmp.replace(root / "resume.pt")
            with (root / "validation.jsonl").open("a") as f:
                f.write(json.dumps(record, allow_nan=False) + "\n")
            if done or epoch == args.max_epochs:
                write(
                    root / "progress.json",
                    dict(
                        row,
                        state="completed",
                        time=time.time(),
                        reason="plateau" if done else "epoch_cap",
                        best=best,
                    ),
                )
            sync[0] = plateau.cuts
            sync[1] = int(done)
        dist.broadcast(sync, 0)
        plateau.cuts, done = sync.tolist()
        if done:
            break


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path("cache/rt50"))
    p.add_argument("--out", type=Path, default=Path("runs/rt50"))
    p.add_argument("--config", type=Path, default=Path("configs/robotwin_large.json"))
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-epochs", type=int, default=40)
    p.add_argument("--max-epochs", type=int, default=120)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.batch <= 8 or not 1 <= args.min_epochs <= args.max_epochs:
        p.error("Invalid batch or epoch budget")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(minutes=20))
    try:
        with torch.cuda.stream(torch.cuda.Stream()):
            run(args)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
