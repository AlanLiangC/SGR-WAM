"""Joint end-to-end training on a single node using cached frozen visual features."""

import argparse
import json
import math
import os
import time
from dataclasses import asdict
from datetime import timedelta
from hashlib import sha256
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import save_file

from .data import Cache, load_index
from .gpu import Memory
from .model import WAM, Config, losses
from .validation import Validation


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("cache/loop-dense"))
    p.add_argument("--resets", type=Path, default=Path("cache/resets"))
    p.add_argument("--config", type=Path, default=Path("configs/reactive.json"))
    p.add_argument(
        "--out", type=Path, default=Path(os.environ.get("SGR_RUN", "runs/train"))
    )
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=128, help="Per GPU")
    p.add_argument("--interval", type=int, default=400)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eager", action="store_true")
    p.add_argument(
        "--paired-contact",
        action="store_true",
        help="Sample RoboTwin contacts with identical joint targets and different physical outcomes",
    )
    p.add_argument(
        "--known-effects-only",
        action="store_true",
        help="Supervise only observed predicates on RoboTwin offline trajectories",
    )
    p.add_argument(
        "--lift-only",
        action="store_true",
        help="Ablate preceding-goal labels on the measured reset data",
    )
    p.add_argument(
        "--no-reset",
        action="store_true",
        help="Ablate physical reset rows in training only",
    )
    p.add_argument(
        "--no-dropout", action="store_true", help="Ablate proprioception corruption"
    )
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if min(a.steps, a.lr, a.interval) <= 0 or a.batch < 12:
        p.error("Invalid training length, rate or batch")
    return a


def save(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2, default=str, allow_nan=False) + "\n")
    tmp.replace(path)


def export(net, tokens, manifest, root):
    tensors = {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}
    tensors["instruction_tokens"] = tokens
    tmp = root / "model.tmp"
    save_file(tensors, tmp)
    manifest = manifest | {"weights_sha256": sha256(tmp.read_bytes()).hexdigest()}
    tmp.replace(root / "policy.safetensors")
    save(root / "policy.json", manifest)


class Step:
    """Capture the whole update including optimizer and one collective."""

    def __init__(self, net, cache, opt, args):
        self.net, self.cache, self.opt, self.batch = net, cache, opt, args.batch
        params = [p for p in net.parameters() if p.requires_grad]
        self.grad = net.mean.new_empty(sum(p.numel() for p in params))
        pos = 0
        for p in params:
            p.grad = self.grad[pos : pos + p.numel()].view_as(p)
            pos += p.numel()
        self.metrics = self.grad.new_zeros(5)
        self.graph = None
        self.capture = not args.eager

    def update(self):
        self.grad.zero_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            value, parts = losses(
                self.net, self.cache.sample(self.batch), self.cache.tokens
            )
        value.backward()
        if dist.get_world_size() > 1:
            reduced = self.grad.bfloat16()
            dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
            self.grad.copy_(reduced).div_(dist.get_world_size())
        norm = torch.linalg.vector_norm(self.grad)
        torch._assert_async(norm.isfinite() & value.isfinite(), "Nonfinite update")
        self.grad.mul_((1.0 / (norm + 1e-6)).clamp(max=1.0))
        self.opt.step()
        self.metrics.add_(parts)

    def __call__(self, iteration):
        if not self.capture or iteration <= 5:
            self.update()
            return
        if self.graph is None:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.update()
        self.graph.replay()


def run(args, device):
    rank, world = dist.get_rank(), dist.get_world_size()
    if rank == 0:
        if args.out.exists() and any(args.out.iterdir()) and not args.resume:
            raise FileExistsError(f"Use a new --out or --resume for {args.out}")
        args.out.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    torch.manual_seed(args.seed)
    meta, tokens = load_index(args.base)
    config = json.loads(args.config.read_text())
    if args.no_dropout:
        config["proprio_dropout"] = 0.0
    cfg = Config(**config)
    if cfg.horizon != 24 or cfg.period != 4 or cfg.slots != 12:
        raise ValueError("The supplied reset corpus uses H=24, period=4 and 12 slots")
    weights = Path(torch.hub.get_dir()) / "checkpoints/resnet18-f37072fd.pth"
    net = WAM(cfg, meta["stats"], weights).to(device).train()
    params = [p for p in net.parameters() if p.requires_grad]
    lr = torch.tensor(args.lr, device=device)
    optimizer = torch.optim.AdamW(
        params, lr=lr, fused=True, capturable=True, weight_decay=0.01
    )
    start, best = 0, math.inf
    if args.resume:
        previous = json.loads((args.out / "settings.json").read_text())
        if (
            previous["config"] != asdict(cfg)
            or previous["options"]["no_reset"] != args.no_reset
            or previous["options"].get("paired_contact", False) != args.paired_contact
            or previous["options"].get("known_effects_only", False)
            != args.known_effects_only
            or previous["options"].get("lift_only", True) != args.lift_only
            or previous["base_sha256"]
            != sha256((args.base / "semantic.json").read_bytes()).hexdigest()
        ):
            raise ValueError("Cannot resume with changed training data or architecture")
        state = torch.load(
            args.out / "resume.pt", map_location=device, weights_only=True
        )
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        lr = optimizer.param_groups[0]["lr"]
        start, best = state["step"], state["best"]
        del state
        if start >= args.steps:
            raise ValueError("--steps must exceed the saved step")
    torch.cuda.manual_seed(args.seed + rank + start * world)
    monitor = Memory(device)
    cache = Cache(net, meta, tokens, args)
    valid = Validation(net, args, meta, tokens) if not rank else None
    mem = monitor.report(50)
    manifest = {
        "format": "sgr-reactive-v2",
        "mode": "reactive",
        "config": asdict(cfg),
        "parameters": sum(p.numel() for p in params),
        "objective": "staircase_fm+isomorphic_intent+semantic_gate+latent_dynamics",
        "stats": meta["stats"],
        "tasks": meta["tasks"],
        "holdout": meta["holdout"],
        "sentences": meta["sentences"],
        "training": cache.summary,
        "noise_scale": 0.25,
        "reset_supervision": not args.no_reset,
        "contact_supervision": not args.lift_only and not args.no_reset,
    }
    if meta.get("benchmark"):
        manifest["benchmark"] = meta["benchmark"]
    if not rank:
        settings = {
            "options": vars(args),
            "world": world,
            "config": asdict(cfg),
            "data": cache.summary,
            "parameters": manifest["parameters"],
            "initial_memory": mem,
            "base_sha256": sha256(
                (args.base / "semantic.json").read_bytes()
            ).hexdigest(),
        }
        save(args.out / ("resumed.json" if args.resume else "settings.json"), settings)
        print(
            "Ready",
            manifest["parameters"],
            "parameters, GPU live %",
            [v["live_pct"] for v in mem],
            flush=True,
        )
    step = Step(net, cache, optimizer, args)
    warm = min(200, max(1, args.steps // 12))
    dist.barrier()
    torch.cuda.synchronize()
    tic = time.perf_counter()
    last = start
    for i in range(start + 1, args.steps + 1):
        scale = min(i / warm, 1.0) * (
            0.1
            + 0.9
            * math.cos(math.pi / 2 * max(0, i - warm) / max(1, args.steps - warm)) ** 2
        )
        lr.fill_(args.lr * scale)
        step(i - start)
        validate = i % args.interval == 0 or i == args.steps
        if not validate and i % 100 and i != start + 10:
            continue
        metrics = step.metrics / (i - last)
        dist.all_reduce(metrics, op=dist.ReduceOp.AVG)
        step.metrics.zero_()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - tic
        mem = monitor.report(50)
        if not rank:
            record = dict(
                step=i,
                lr=args.lr * scale,
                seconds=elapsed,
                windows_per_second=world * args.batch * (i - last) / elapsed,
                **dict(
                    zip(
                        ("fm", "intent", "gate", "world", "phase"),
                        metrics.tolist(),
                        strict=True,
                    )
                ),
            )
            if validate:
                record.update(valid.measure(net))
                if record["selection"] < best:
                    best = record["selection"]
                    export(
                        net,
                        tokens,
                        manifest | {"step": i, "validation": record},
                        args.out,
                    )
                temp = args.out / "resume.tmp"
                torch.save(
                    {
                        "step": i,
                        "best": best,
                        "model": net.state_dict(),
                        "optimizer": optimizer.state_dict(),
                    },
                    temp,
                )
                temp.replace(args.out / "resume.pt")
            print(json.dumps(record, allow_nan=False), flush=True)
            with (args.out / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(record | {"memory": mem}, allow_nan=False) + "\n")
        dist.barrier()
        torch.cuda.synchronize()
        last, tic = i, time.perf_counter()


def main():
    args = arguments()
    dev = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(dev)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    dist.init_process_group("nccl", device_id=dev, timeout=timedelta(minutes=20))
    try:
        with torch.cuda.stream(torch.cuda.Stream(device=dev)):
            run(args, dev)
            torch.cuda.synchronize()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
