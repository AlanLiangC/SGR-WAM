"""Isolate one train demonstration and test the full policy with recorded feedback."""

import argparse
import json
import math
import os
from copy import copy
from dataclasses import asdict
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.distributed as dist

from .data import Cache, load_index, training_example
from .flow import RollingBuffer
from .gpu import Memory
from .model import WAM, Config
from .observations import ACTION_DIM, demo_images, read_joints
from .policy import Bundle, Policy, advance
from .train import Step, export, save


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True)
    p.add_argument("--demo", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", type=Path, default=Path("cache/loop-dense"))
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/reactive"))
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tail", action="store_true", help="Include final partial windows")
    p.add_argument(
        "--trace",
        type=Path,
        help="Use a verified successful expert replay as a control",
    )
    p.add_argument("--no-dropout", action="store_true")
    p.add_argument(
        "--reanchor",
        type=float,
        default=0.0,
        help="Perturb observed joints before encoding relative action targets",
    )
    p.set_defaults(eager=False, no_reset=True, lift_only=False)
    args = p.parse_args()
    if (
        min(args.steps, args.batch, args.lr) <= 0
        or args.reanchor < 0
        or (args.out.exists() and any(args.out.iterdir()))
    ):
        p.error("Need positive hyperparameters and a fresh --out")
    return args


def read_demo(args, ep):
    with h5py.File(ep["path"]) as f:
        a = read_joints(f, "action")
        q = read_joints(f, "state")
        rgb = demo_images(f, np.arange(len(q)))
    if args.trace:
        row = json.loads(args.trace.read_text())
        if (
            row["task"],
            row["source_demo"],
            row["success"],
            row["variant"],
            row["mode"],
        ) != (args.task, ep["id"], True, "expert", "fitcheck"):
            raise ValueError("Expected successful matched expert control")
        with np.load(args.trace.with_suffix(".npz"), allow_pickle=False) as z:
            n = min(len(q), len(z["action"]))
            if not np.array_equal(z["action"][:n], a[:n]) or len(z["q"]) < n:
                raise ValueError(
                    "Replay must have every native-rate observation and action"
                )
            rgb, q, a = z["rgb"][:n], z["q"][:n], a[:n]
    return rgb, q, a


@torch.no_grad()
def population(net, cache, episodes):
    """All train episodes, true images and joints, free pointer and rolling queue."""
    net.eval()
    device = net.mean.device
    sizes = np.array([e["size"] for e in episodes])
    offsets = np.cumsum(sizes) - sizes
    goals = net.instruction(cache.tokens).goals
    slot = torch.zeros(len(sizes), device=device, dtype=torch.long)
    flow = RollingBuffer(net, torch.Generator(device=device).manual_seed(0), 0.25)
    results = []
    for t in range(0, int(sizes.max()), net.cfg.period):
        ids = torch.as_tensor(offsets + np.minimum(t, sizes - 1), device=device)
        rows = cache.info.index_select(0, ids)
        rgb = cache.features.index_select(0, ids)
        q = rows[:, :ACTION_DIM]
        target = rows[:, ACTION_DIM:-6].reshape(len(q), 24, -1)[:, : net.cfg.period]
        text, phase = rows[:, -6:-4].long().unbind(1)
        g = goals[text, slot]
        z = net.bottleneck(rgb, g)
        p = net.progress(z, g).sigmoid()
        slot = advance(slot, p, net.cfg)
        output = flow.update(net.context(z, goals[text, slot], q, p), q)
        err = (net.decode(q, output) - target).abs().mean((1, 2))
        hold = (q[:, None] - target).abs().mean((1, 2))
        results.append(torch.stack([err, hold, (slot == phase).float()], 1))
    data = torch.stack(results, 1).cpu().numpy()
    result = {}
    for name in sorted({e["task"] for e in episodes}):
        ids = [i for i, e in enumerate(episodes) if e["task"] == name]
        mean = np.mean([data[i, : (sizes[i] + 3) // 4].mean(0) for i in ids], 0)
        result[name] = dict(
            episodes=len(ids),
            mae=float(mean[0]),
            hold=float(mean[1]),
            slot_accuracy=float(mean[2]),
        )
    return result


@torch.no_grad()
def isolate(cache, net, episodes, ep, demo, args):
    offset = sum(e["size"] for e in episodes[: episodes.index(ep)])
    rgb, q, a = demo
    n = len(q) if args.tail else len(q) - net.cfg.horizon + 1
    if not args.trace and not args.tail:
        if n != ep["size"]:
            raise ValueError("Window count differs")
        cache.groups = [torch.arange(offset, offset + n, device=net.mean.device)]
        return
    # A disjoint copy prevents these diagnostics from changing population measurements.
    cache.features = torch.cat(
        [
            net.visual_tokens(x)
            for x in torch.as_tensor(rgb[:n], device=net.mean.device).split(128)
        ]
    )
    ids = np.arange(n)
    future = np.minimum(ids + net.cfg.period, n - 1)
    phase = np.searchsorted([t for t, _ in ep["events"]], ids, side="right")
    actions = a[np.minimum(ids[:, None] + np.arange(net.cfg.horizon), len(q) - 1)]
    info = np.column_stack(
        [
            q[:n],
            actions.reshape(n, -1),
            np.full(n, ep["text"]),
            phase,
            phase[future],
            np.ones(n),
            np.zeros(n),
            future,
        ]
    )
    cache.info = torch.as_tensor(info, dtype=torch.float32, device=net.mean.device)
    cache.groups = [torch.arange(n, device=net.mean.device)]


def teacher(bundle, demo, sentence, ep, path):
    rgb, q, a = demo
    agent = Policy(bundle, seed=0)
    output, events = [], []
    for t in range(0, len(q), bundle.period):
        cmd, event = agent.propose(rgb[t], q[t], sentence)
        output.append(cmd)
        events.append(event)
    pred = np.concatenate(output)[: len(q)]
    if path is not None:
        np.savez(path, action=pred, target=a, q=q)
    err = np.abs(pred - a)
    hold = np.abs(q[np.arange(len(q)) // bundle.period * bundle.period] - a)
    phase = np.searchsorted(
        [t for t, _ in ep["events"]], np.arange(0, len(q), bundle.period), side="right"
    )
    slots = np.array([e["slot"] for e in events])
    return dict(
        mae=float(err.mean()),
        hold=float(hold.mean()),
        body_mae=float(err[:-23].mean()),
        tail_mae=float(err[-23:].mean()),
        arm_mae=float(err.reshape(-1, 7)[:, :6].mean()),
        grip_mae=float(err[:, 6::7].mean()),
        slot_accuracy=float((phase == slots).mean()),
        advances=[e["step"] for e in events if e["advanced"]],
    )


def run(args, device):
    args.out.mkdir(parents=True, exist_ok=True)
    meta, tokens = load_index(args.base)
    episodes = [e for e in meta["episodes"] if e["split"] == "train"]
    ep = training_example(meta, args.task, args.demo)
    baseline = Bundle(args.checkpoint, device)
    config = dict(baseline.info["config"])
    if args.no_dropout or args.reanchor:
        config["proprio_dropout"] = 0.0
    cfg = Config(**config)
    torch.manual_seed(args.seed)
    weights = Path(torch.hub.get_dir()) / "checkpoints/resnet18-f37072fd.pth"
    net = WAM(cfg, meta["stats"], weights).to(device).train()
    monitor = Memory(device)
    bank = Cache(net, meta, tokens, args)
    report = dict(
        options=vars(args), episode=ep, reference=baseline.info["weights_sha256"]
    )
    demo = read_demo(args, ep)
    sentence = meta["sentences"][ep["text"]]
    report["before"] = teacher(baseline, demo, sentence, ep, args.out / "before.npz")
    report["train_split_before"] = population(baseline.net, bank, episodes)
    save(args.out / "check.json", report)
    print("before", report["before"], flush=True)
    cache = copy(bank)
    isolate(cache, net, episodes, ep, demo, args)
    if args.reanchor:
        # Base losses compute (a-q)/scale. Moving this observation before
        # losses teaches a correction instead of applying the same delta.
        sample = cache.sample

        def corrected(batch):
            x, x_next, q, a, labels = sample(batch)
            return x, x_next, q + args.reanchor * torch.randn_like(q), a, labels

        cache.sample = corrected
    opt_params = [p for p in net.parameters() if p.requires_grad]
    lr = torch.tensor(args.lr, device=device)
    opt = torch.optim.AdamW(
        opt_params, lr=lr, fused=True, capturable=True, weight_decay=0.01
    )
    step = Step(net, cache, opt, args)
    warm = min(200, max(1, args.steps // 12))
    last = 0
    net.train()
    report["memory"] = [monitor.report(50)[0]]
    for i in range(1, args.steps + 1):
        progress = max(0, i - warm) / max(1, args.steps - warm)
        lr.fill_(
            args.lr
            * min(i / warm, 1.0)
            * (0.1 + 0.9 * math.cos(math.pi / 2 * progress) ** 2)
        )
        step(i)
        if i % 250 == 0 or i == args.steps:
            parts = (step.metrics / (i - last)).tolist()
            last = i
            step.metrics.zero_()
            memory = monitor.report(50)[0]
            report["memory"].append(memory)
            print("step", i, "losses", parts, "live", memory["live_pct"], flush=True)
    manifest = dict(
        format="sgr-reactive-v2",
        mode="reactive",
        config=asdict(cfg),
        parameters=sum(p.numel() for p in opt_params),
        objective=baseline.info["objective"],
        stats=meta["stats"],
        tasks=[args.task],
        holdout=meta["holdout"],
        sentences=meta["sentences"],
        fit_demo=[args.task, ep["id"]],
        noise_scale=0.25,
        step=args.steps,
        reset_supervision=False,
        contact_supervision=False,
        training=dict(
            windows=len(cache.groups[0]), trace=bool(args.trace), tail=args.tail
        ),
    )
    export(net, tokens, manifest, args.out)
    fitted = Bundle(args.out, device)
    report["after"] = teacher(fitted, demo, sentence, ep, args.out / "after.npz")
    report["train_split_after"] = population(fitted.net, bank, episodes)
    report["checkpoint"] = fitted.info["weights_sha256"]
    save(args.out / "check.json", report)
    print("after", report["after"], flush=True)


def main():
    args = arguments()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl",
        init_method="tcp://127.0.0.1:" + os.environ.get("MASTER_PORT", "29661"),
        rank=0,
        world_size=1,
        device_id=device,
    )
    try:
        with torch.cuda.stream(torch.cuda.Stream(device=device)):
            run(args, device)
            torch.cuda.synchronize()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
