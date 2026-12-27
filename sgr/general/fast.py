"""Single-node GPU-resident training for the independent RoboDojo WAM."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
import torch.distributed as dist

from .evaluate import evaluate
from .feature_cache import Cache
from .gpu import Memory
from .steps import Step, timed
from .train import checkpoint, parser, prepare_model, resume


def options(argv=None):
    p = parser(fast=True, description=__doc__)
    p.set_defaults(
        workers=2, mode=None, steps=None, interval=None, lr=None, weight=None
    )
    p.add_argument(
        "--correction-share",
        type=float,
        default=None,
        help="Imitation batch fraction for verified rollout corrections",
    )
    p.add_argument("--batch", default="auto", help="Per GPU and per stream, or auto")
    p.add_argument(
        "--candidates",
        type=int,
        nargs="+",
        default=[256, 512, 1024, 2048],
        help="Per-GPU batch sizes to profile for --batch auto",
    )
    p.add_argument(
        "--min-vram",
        type=float,
        default=50,
        help="Minimum per-device memory percentage (>= 50)",
    )
    p.add_argument("--cache-dtype", choices=["auto", "fp32", "bf16"], default="auto")
    p.add_argument("--encode-batch", type=int, default=128)
    p.add_argument("--eager", action="store_true", help="Disable CUDA graphs")
    p.add_argument(
        "--torch-gather",
        action="store_true",
        help="Use PyTorch instead of Triton to gather features",
    )
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument(
        "--benchmark",
        action="store_true",
        help="Sample, forward, backward, average and clip gradients without any optimizer or checkpoint",
    )
    p.add_argument(
        "--bench-steps",
        type=int,
        help="Timed steps per candidate, default 100 for benchmarking, 30 for tuning",
    )
    p.add_argument("--report", type=Path, help="Optional --benchmark JSON output")
    args = p.parse_args(argv)
    args.mode = args.mode or ("bc" if args.benchmark else "joint")
    preset = args.mode == "joint" and args.data is None
    for key, value in {
        "steps": 1400 if preset else 10000,
        "interval": 200 if preset else 1000,
        "lr": 5e-5 if preset else 3e-4,
        "weight": 0.1 if preset else 1.0,
        "correction_share": 1 / 64 if preset else 0.0,
    }.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if preset and not args.resume and not args.init:
        args.init = Path("checkpoints/bc-five")
    if not 0 <= args.correction_share < 1 or (
        args.correction_share and args.mode != "joint"
    ):
        p.error(
            "--correction-share must be in [0,1) and applies only to joint training"
        )
    args.check = args.benchmark
    args.default_data = args.data is None and args.mode == "bc"
    if args.data is None:
        args.data = Path("cache/dense" if args.mode == "bc" else "cache/loop-joint")
    if args.out is None:
        if args.resume and args.mode == "joint":
            p.error("Pass the joint checkpoint directory with --resume --out DIRECTORY")
        args.out = Path(
            "checkpoints/bc"
            if args.mode == "bc"
            else os.environ.get("SGR_NEW_RUN", "checkpoints/joint-run")
        )
    if args.bench_steps is None:
        args.bench_steps = 100 if args.benchmark else 30
    if args.batch != "auto":
        try:
            args.candidates = [int(args.batch)]
        except ValueError:
            p.error("--batch must be auto or an integer")
    if (
        min(
            *args.candidates,
            args.bench_steps,
            args.steps,
            args.interval,
            args.log_every,
            args.encode_batch,
            args.lr,
            args.weight,
        )
        <= 0
        or min(args.workers, args.val_limit) < 0
    ):
        p.error(
            "Training sizes and rates must be positive, workers and val-limit non-negative"
        )
    if not 50 <= args.min_vram < 100:
        p.error("--min-vram must be at least 50 and below 100")
    if args.resume and args.benchmark:
        p.error("Benchmarks do not restore optimizers. Use --init for a BC warm start")
    if args.report and not args.benchmark:
        p.error("--report requires --benchmark")
    return args


def setup_files(args):
    print(f"Mode={args.mode} data={args.data} output={args.out}", flush=True)
    if args.default_data and not (args.data / "index.json").exists():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "sgr.general.prepare",
                "--tasks",
                "push_T",
                "press_by_number",
                "stack_blocks",
                "insert_tubes",
                "swap_T",
                "--holdout",
                "swap_T",
                "--stride",
                "1",
                "--workers",
                str(min(40, len(os.sched_getaffinity(0)))),
                "--device",
                "cpu",
                "--out",
                str(args.data),
            ],
            check=True,
        )
    if not (args.data / "index.json").is_file():
        raise FileNotFoundError(
            f"Missing {args.data}/index.json. See docs/training.md for data preparation"
        )
    if (
        not args.benchmark
        and not args.resume
        and args.out.exists()
        and any(args.out.iterdir())
    ):
        raise FileExistsError(
            f"{args.out} is nonempty. Supply a new --out or use --resume"
        )
    if args.report and args.report.exists():
        raise FileExistsError(f"Choose a new --report path: {args.report}")


def append(path, item):
    with path.open("a") as file:
        file.write(json.dumps(item, default=str, allow_nan=False) + "\n")


def fingerprint(net):
    """Verify both initial state agreement and no-update benchmark behavior."""
    h = hashlib.sha256()
    for tensor in net.state_dict().values():
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    local = torch.tensor(list(h.digest()), dtype=torch.uint8, device=net.mean.device)
    copies = local.new_empty((dist.get_world_size(), local.numel()))
    dist.all_gather_into_tensor(copies, local)
    if not copies.eq(local).all():
        raise RuntimeError("Model states differ across ranks")
    return h.hexdigest()


def tune(net, cache, monitor, args):
    trials = []
    for batch in sorted(set(args.candidates)):
        torch.cuda.manual_seed(args.seed + dist.get_rank())
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        step = Step(net, cache, batch, args.weight, graphs=not args.eager)
        result = timed(step, args.bench_steps, monitor, args.min_vram)
        trials.append(result)
        if not dist.get_rank():
            print("Throughput", json.dumps(result, allow_nan=False), flush=True)
        del step
    return trials


class Update:
    """Initialize Adam moments eagerly, then replay the fused update on-device."""

    def __init__(self, optim, graphs):
        self.optim, self.graphs = optim, graphs
        self.graph = None
        self.first = True

    def __call__(self):
        if self.first or not self.graphs:
            self.optim.step()
            self.first = False
            return
        if self.graph is None:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.optim.step()
        self.graph.replay()


def train(
    args, net, cache, optim, start, meta, demo, data_hash, monitor, settings, writer
):
    rank = dist.get_rank()
    if not rank:
        args.out.mkdir(parents=True, exist_ok=True)
        append(args.out / "settings.jsonl", {**vars(args), **settings})
    batch = settings["batch_per_gpu"]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.manual_seed(args.seed + start * dist.get_world_size() + rank)
    step = Step(net, cache, batch, args.weight, graphs=not args.eager)
    update = Update(optim, not args.eager)
    dist.barrier()
    torch.cuda.synchronize()
    begin = tic = time.monotonic()
    pending = None
    validation = [] if 0 < args.val_limit <= 1024 else None
    count = 0
    for current in range(start + 1, args.steps + 1):
        step()
        update()
        count += 1
        save = current % args.interval == 0 or current == args.steps
        if not save and current % args.log_every and current != start + 1:
            continue
        flow, bce = step.losses(count)
        elapsed = time.monotonic() - tic
        mem = monitor.report(args.min_vram)
        if not rank:
            item = dict(
                step=current,
                flow=flow,
                bce=bce if args.mode == "joint" else None,
                windows_per_second=round(
                    count
                    * batch
                    * dist.get_world_size()
                    * len(cache.samplers)
                    / elapsed,
                    1,
                ),
                vram=mem,
            )
            if save:
                saved = time.monotonic()
                item["validation"] = evaluate(
                    net,
                    args.data,
                    "val",
                    semantic=args.mode == "joint",
                    batch_size=min(batch, 128),
                    limit=args.val_limit,
                    frozen_batches=validation,
                )
                net.train()
                if pending is not None:
                    pending.result()
                pending = checkpoint(
                    args,
                    net,
                    optim,
                    meta,
                    demo.vectors,
                    current,
                    data_hash,
                    pool=writer,
                )
                if current == args.steps:
                    pending.result()
                item["validation_and_snapshot_s"] = round(time.monotonic() - saved, 3)
            item["elapsed_s"] = round(time.monotonic() - begin, 3)
            append(args.out / "metrics.jsonl", item)
            print(json.dumps(item, allow_nan=False), flush=True)
        if save:
            dist.barrier()
        count = 0
        tic = time.monotonic()


def run(args, device):
    rank = dist.get_rank()
    if not rank:
        setup_files(args)
    dist.barrier()
    monitor = Memory(device)
    net, meta, data_hash, demo, measured = prepare_model(args, device, verbose=not rank)
    if not args.benchmark:
        optim = torch.optim.AdamW(
            [p for p in net.parameters() if p.requires_grad],
            lr=args.lr,
            weight_decay=0.01,
            fused=True,
            capturable=True,
            foreach=False,
        )
        start, meta = resume(args, net, optim, data_hash, meta)
    net.train()
    before = fingerprint(net)
    tic = time.monotonic()
    cache = Cache(net, demo, measured, monitor, args)
    ready = monitor.report(args.min_vram)
    cache_s = time.monotonic() - tic
    settings = dict(
        mode=args.mode,
        world_size=dist.get_world_size(),
        model=asdict(net.cfg),
        gpu=torch.cuda.get_device_name(device),
        torch_version=str(torch.__version__),
        cuda_version=torch.version.cuda,
        nccl_version=torch.cuda.nccl.version(),
        data_hash=data_hash,
        summary=meta["summary"],
        graph=not args.eager,
        gather="torch" if args.torch_gather else "triton",
        layout={**asdict(cache.plan), "dtype": str(cache.plan.dtype)},
        cache_s=round(cache_s, 3),
        vram_after_cache=ready,
        initial_sha256=before,
        min_vram=args.min_vram,
    )
    if not rank:
        print("Cache ready", json.dumps(settings, allow_nan=False), flush=True)
    if args.benchmark or len(args.candidates) > 1:
        trials = tune(net, cache, monitor, args)
        winner = max(trials, key=lambda r: r["windows_per_second"])
        batch = winner["batch_per_gpu"]
        settings["trials"] = trials
        after = fingerprint(net)
        if after != before:
            raise RuntimeError("Unexpected parameter update during benchmarking")
        settings["after_benchmark_sha256"] = after
    else:
        batch = args.candidates[0]
    settings["batch_per_gpu"] = batch
    if not rank:
        print(
            f"Selected {batch} per GPU, {batch * dist.get_world_size()} per stream globally",
            flush=True,
        )
    if args.benchmark:
        if not rank:
            settings["optimizer_steps"] = 0
            if args.report:
                args.report.parent.mkdir(parents=True, exist_ok=True)
                with args.report.open("x") as f:
                    json.dump(settings, f, indent=2, allow_nan=False)
                    f.write("\n")
            print(
                "Benchmark complete. Weights unchanged. No optimizer or policy created.",
                flush=True,
            )
        return
    with ThreadPoolExecutor(1) as writer:
        train(
            args,
            net,
            cache,
            optim,
            start,
            meta,
            demo,
            data_hash,
            monitor,
            settings,
            writer,
        )


def main():
    args = options()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This launcher requires BF16 GPUs")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=30))
    try:
        with torch.cuda.stream(torch.cuda.Stream(device=device)):
            run(args, device)
            torch.cuda.synchronize()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
