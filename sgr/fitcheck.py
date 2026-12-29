"""Isolate one train demonstration and test the full policy with recorded feedback."""

import argparse
import json
import math
import os
import time
from copy import copy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
import torch.distributed as dist

from .data import Cache, demo_rows, load_index, training_example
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
        "--wait-trace",
        type=int,
        default=0,
        help="Seconds to wait for the live collector after caching features",
    )
    p.add_argument(
        "--trace",
        type=Path,
        help="Use a verified successful expert replay as a control",
    )
    p.add_argument("--no-dropout", action="store_true")
    p.add_argument(
        "--audit",
        type=Path,
        help="Measure a previous single-demo model and a repeat training curve against same-task validation episodes",
    )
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
    if ep.get("backend") == "robotwin":
        trace = Path(ep["path"])
        if (
            args.trace
            or not args.tail
            or sha256(trace.read_bytes()).hexdigest() != ep["trace_sha256"]
        ):
            raise ValueError("Expected the original RoboTwin qpos trace, with --tail")
        with np.load(trace, allow_pickle=False) as data:
            return data["rgb"], data["q"], data["action"]
    with h5py.File(ep["path"]) as f:
        a = read_joints(f, "action")
        if not args.trace:
            q = read_joints(f, "state")
            return demo_images(f, np.arange(len(q))), q, a
    row = json.loads(args.trace.read_text())
    if (
        row["task"],
        row["source_demo"],
        row["success"],
        row["variant"],
    ) != (args.task, ep["id"], True, "expert") or row["mode"] not in {
        "fitcheck",
        "snapshot",
    }:
        raise ValueError("Expected successful matched expert control")
    with np.load(args.trace.with_suffix(".npz"), allow_pickle=False) as z:
        rgb, q, commands = z["rgb"], z["q"], z["action"]
    n = min(len(a), len(commands))
    if n == 0 or not np.array_equal(commands[:n], a[:n]) or min(len(rgb), len(q)) < n:
        raise ValueError("Replay must have every native-rate observation and action")
    if row["mode"] == "snapshot" and (
        not (len(rgb) == len(q) == len(commands) == n == row["steps"])
        or sha256(rgb[0].tobytes()).hexdigest() != row["rgb_sha256"]
        or sha256(q[0].tobytes()).hexdigest() != row["q_sha256"]
        or not args.tail
    ):
        raise ValueError(
            "Snapshot training requires a complete, matched trace and --tail"
        )
    return rgb[:n], q[:n], commands[:n]


@torch.no_grad()
def population(net, cache, episodes, *, per_episode=False):
    """Recorded images and joints, free pointer and rolling queue, complete windows."""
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
    means = [data[i, : (n + 3) // 4].mean(0) for i, n in enumerate(sizes)]
    if per_episode:
        return np.stack(means)
    result = {}
    for name in sorted({e["task"] for e in episodes}):
        ids = [i for i, e in enumerate(episodes) if e["task"] == name]
        mean = np.mean([means[i] for i in ids], 0)
        result[name] = dict(
            episodes=len(ids),
            mae=float(mean[0]),
            hold=float(mean[1]),
            slot_accuracy=float(mean[2]),
        )
    return result


@torch.no_grad()
def audit_panel(args, meta, ep, net, tokens):
    """Use the exact same frame selection for the fitted and unseen trajectories."""
    valid = [
        e
        for e in meta["episodes"]
        if e["task"] == ep["task"] and e["source"] == "demo" and e["split"] == "val"
    ]
    if not valid or any(e["id"] == ep["id"] or e["path"] == ep["path"] for e in valid):
        raise ValueError("Expected disjoint validation trajectories")
    episodes = [ep, *valid]
    rows, features = [], []
    for e in episodes:
        rgb, q, a, info = demo_rows(args.base, e)
        rows.append(np.column_stack([q, a.reshape(len(q), -1), info, np.zeros(len(q))]))
        for start in range(0, len(rgb), 128):
            x = torch.as_tensor(rgb[start : start + 128].copy(), device=net.mean.device)
            features.append(net.visual_tokens(x))
    panel = SimpleNamespace(
        tokens=tokens,
        features=torch.cat(features),
        info=torch.as_tensor(
            np.concatenate(rows), device=net.mean.device, dtype=torch.float32
        ),
    )

    def measure(model):
        train = model.training
        data = population(model, panel, episodes, per_episode=True)
        model.train(train)
        return dict(
            train_mae=float(data[0, 0]),
            val_mae=float(data[1:, 0].mean()),
            val_each=data[1:, 0].tolist(),
            train_slot=float(data[0, 2]),
            val_slot=float(data[1:, 2].mean()),
        )

    reference = Bundle(args.audit, net.mean.device)
    if reference.info["fit_demo"] != [ep["task"], ep["id"]]:
        raise ValueError("Different demonstration in audit reference")
    result = dict(
        reference=reference.info["weights_sha256"],
        task=ep["task"],
        demo=ep["id"],
        validation=[e["id"] for e in valid],
        original=measure(reference.net),
        curve=[],
    )

    def record(step):
        result["curve"].append(dict(step=step, **measure(net)))
        save(args.out / "audit.json", result)

    return record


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
    twin = meta.get("benchmark") == "robotwin2"
    if twin and ep.get("backend") != "robotwin":
        raise ValueError("Expected an expert-feasible RoboTwin training scene")
    baseline = None if twin else Bundle(args.checkpoint, device)
    config = (
        json.loads(Path("configs/reactive.json").read_text())
        if twin
        else dict(baseline.info["config"])
    )
    if args.no_dropout or args.reanchor:
        config["proprio_dropout"] = 0.0
    cfg = Config(**config)
    torch.manual_seed(args.seed)
    weights = Path(torch.hub.get_dir()) / "checkpoints/resnet18-f37072fd.pth"
    net = WAM(cfg, meta["stats"], weights).to(device).train()
    monitor = Memory(device)
    bank = Cache(net, meta, tokens, args)
    report = dict(
        options=vars(args),
        episode=ep,
        reference=None if twin else baseline.info["weights_sha256"],
    )
    if args.trace and args.wait_trace:
        deadline = time.monotonic() + args.wait_trace
        while not args.trace.is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError(args.trace)
            time.sleep(1)
    demo = read_demo(args, ep)
    sentence = meta["sentences"][ep["text"]]
    if args.trace and json.loads(args.trace.read_text())["mode"] == "snapshot":
        if json.loads(args.trace.read_text())["instruction"] != sentence:
            raise ValueError("Snapshot instruction differs")
        report["trace_sha256"] = sha256(
            args.trace.with_suffix(".npz").read_bytes()
        ).hexdigest()
    if twin:
        report["trace_sha256"] = ep["trace_sha256"]
    else:
        report["before"] = teacher(
            baseline, demo, sentence, ep, args.out / "before.npz"
        )
        report["train_split_before"] = population(baseline.net, bank, episodes)
    save(args.out / "check.json", report)
    print("Fitting", args.task, ep["id"], report.get("before", {}), flush=True)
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
    if args.audit:
        audit = audit_panel(args, meta, ep, net, bank.tokens)
        audit(0)
    for i in range(1, args.steps + 1):
        progress = max(0, i - warm) / max(1, args.steps - warm)
        lr.fill_(
            args.lr
            * min(i / warm, 1.0)
            * (0.1 + 0.9 * math.cos(math.pi / 2 * progress) ** 2)
        )
        step(i)
        if args.audit and (i in (50, 250, args.steps) or i % 500 == 0):
            audit(i)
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
        objective="staircase_fm+isomorphic_intent+semantic_gate+latent_dynamics"
        if twin
        else baseline.info["objective"],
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
            windows=len(cache.groups[0]), trace=bool(args.trace) or twin, tail=args.tail
        ),
    )
    if twin:
        manifest.update(benchmark="robotwin2", trace_sha256=ep["trace_sha256"])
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
