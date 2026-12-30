"""Independent, paired ablations. Ranks share only the one-time frozen feature load."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import save_file

from ..gpu import Memory
from .data import Bank, schedule
from .model import VARIANTS, Binding, direction


@torch.no_grad()
def validate(net, bank):
    # Initial query, same T5 input within a task, no access to any future image.
    ids = torch.cat(bank.val)
    y, text, q, u, _ = bank.batch(ids, False)
    with torch.autocast("cuda", torch.bfloat16):
        _, p, est = net.policy(y, text, q)
        a = net.action(u) if net.match else None
    picks, hits, pos = [], [], 0
    for group in bank.val:
        sl = slice(pos, pos + len(group))
        truth = torch.arange(len(group), device=u.device)
        picks.append((torch.cdist(est[sl], u[sl]).argmin(1) == truth).float())
        if net.match:
            prob = direction(p[sl]) @ direction(a[sl]).T
            hits.append((prob.argmax(1) == truth).float())
        pos += len(group)
    return {
        "mse": (est - u).square().mean().item(),
        "nearest": torch.cat(picks).mean().item(),
        "match": torch.cat(hits).mean().item() if hits else None,
    }


class TrainStep:
    def __init__(self, net, bank, ids):
        self.net = net
        self.bank = bank
        self.ids = ids.clone()
        self.graph = None

    def backward(self):
        self.net.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            loss, self.values = self.net(*self.bank.batch(self.ids, self.net.dynamics))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)

    def __call__(self, ids, step):
        self.ids.copy_(ids)
        if step == 8:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.backward()
        if self.graph is None:
            self.backward()
        else:
            self.graph.replay()
        return self.values


def fit(args, bank, memory, device, variant, seed, *, factory=Binding):
    out = args.root / "models" / f"{variant}-{seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "done.json").is_file():
        raise FileExistsError(f"Use a new output folder for a different study: {out}")
    torch.manual_seed(seed)
    net = factory(variant).to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0005, weight_decay=0.01, fused=True)
    tag = f"{variant}/{seed}"
    info = dict(
        **bank.info,
        variant=variant,
        seed=seed,
        params=sum(x.numel() for x in net.parameters()),
        gpu=memory.index,
        batch=args.batch,
        epochs=args.epochs,
        selection=args.selection,
    )
    print(tag, info, flush=True)
    step, best, selected = 0, float("inf"), 0
    history = []
    for epoch in range(1, args.epochs + 1):
        started = time.monotonic()
        order = schedule(bank.groups, seed + epoch, args.batch).to(device)
        if not step:
            runner = TrainStep(net, bank, order[0])
        sums = torch.zeros(3, device=device)
        for i, ids in enumerate(order.unbind()):
            phase = (epoch - 1 + i / len(order)) / args.epochs
            opt.param_groups[0]["lr"] = (
                0.0005
                * min((step + 1) / 150, 1)
                * (0.55 + 0.45 * math.cos(math.pi * phase))
            )
            sums.add_(runner(ids, step))
            opt.step()
            step += 1
        metrics = validate(net, bank)
        live = torch.cuda.memory_allocated(device) / memory.total
        if live < 0.5:
            raise RuntimeError("Active data and model below 50% of GPU memory")
        if args.selection == "mse":
            score = metrics["mse"]
        elif args.selection == "retrieval" and net.match:
            score = -metrics["match"]
        else:
            score = -metrics["nearest"]
        if not math.isfinite(score):
            raise ValueError("Nonfinite validation score")
        if score < best:
            best, selected = score, epoch
            save_file(
                {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()},
                out / "weights.tmp",
            )
            (out / "weights.tmp").replace(out / "model.safetensors")
        row = dict(
            epoch=epoch,
            step=step,
            losses=(sums / len(order)).tolist(),
            **metrics,
            seconds=round(time.monotonic() - started, 2),
            active_fraction=round(live, 4),
        )
        print(tag, json.dumps(row, allow_nan=False), flush=True)
        history.append(row)
        if epoch >= 6 and epoch - selected >= 3:
            break
    (out / "done.json").write_text(
        json.dumps(
            dict(info, selected=selected, history=history), indent=2, allow_nan=False
        )
        + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/binding"))
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument(
        "--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS[:4])
    )
    p.add_argument(
        "--selection", choices=("mse", "retrieval", "nearest"), default="mse"
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[17, 71])
    p.add_argument(
        "--local-load",
        action="store_true",
        help="Read features independently on each worker without a collective",
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    local = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    memory = Memory(device)
    if args.local_load:
        rank, world = (
            int(os.environ.get("RANK", "0")),
            int(os.environ.get("WORLD_SIZE", "1")),
        )
    elif "RANK" in os.environ:
        dist.init_process_group("nccl", device_id=device)
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1
    jobs = [(v, s) for s in args.seeds for v in args.variants]
    if world > len(jobs) or len(set(jobs)) != len(jobs):
        raise ValueError("Need a unique run for each worker")
    print("Loading verified training features", rank, flush=True)
    bank = Bank(device)
    if rank == 0:
        args.root.mkdir(exist_ok=True, parents=True)
        save_file(bank.metadata(), args.root / "normalization.safetensors")
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.default_stream())
    with torch.cuda.stream(stream):
        for variant, seed in jobs[rank::world]:
            fit(args, bank, memory, device, variant, seed)
    stream.synchronize()


if __name__ == "__main__":
    main()
