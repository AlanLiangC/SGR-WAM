"""Train one shared proposer and, with measured outcomes, an action-conditioned WAM."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from .data import Windows
from .evaluate import evaluate, move
from .model import Config, WAM
from .policy import Bundle, digest, publish, snapshot


def batches(data, batch, workers, device, seed):
    # Give every represented task equal total probability in this stream.
    counts = Counter(data.tasks)
    weights = [1 / counts[t] for t in data.tasks]
    sampler = WeightedRandomSampler(
        weights,
        max(batch, len(data)),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
    loader = DataLoader(
        data,
        batch_size=batch,
        sampler=sampler,
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    while True:
        for x in loader:
            yield move(x, device)


def loss(net, demonstration, measured=None, weight=1.0):
    pos = demonstration
    state = net.encode(pos["rgb"], pos["q"], pos["text"])
    flow = net.flow_loss(state, pos["q"], pos["action"])
    semantic = flow.new_zeros(())
    if measured is not None:
        m = measured
        state = net.encode(m["rgb"], m["q"], m["text"])
        semantic = net.outcome_loss(state, m["q"], m["action"], m["y"])
    return flow + weight * semantic, torch.stack((flow.detach(), semantic.detach()))


def prepare_model(args, device, *, verbose=True):
    """Use identical input checks, normalization and initial weights in both trainers."""
    torch.manual_seed(args.seed)
    demo = Windows(args.data, "train", "taught")
    meta, data_hash = demo.meta, digest(args.data / "index.json")
    if not len(demo):
        raise ValueError("Empty training split")
    measured = Windows(args.data, "train", "observed") if args.mode == "joint" else None
    if measured is not None and not 0 < measured.positives < len(measured):
        raise ValueError(
            "Joint training needs both observed outcomes in train. Collect events or provide labels. "
            "Use --mode bc for demonstrations alone"
        )
    if verbose and measured is not None:
        # Sparse tasks can make task identity alone predictive. Report coverage explicitly.
        positives = Counter()
        for ep in meta["episodes"]:
            if ep["split"] == "train":
                positives[ep["task"]] += ep["positive"]
        count = Counter(measured.tasks)
        coverage = {
            task: [positives[task], count[task] - positives[task]]
            for task in sorted(set(meta["tasks"]) - set(meta["holdout"]))
        }
        print("Observed [yes, no] per training task", json.dumps(coverage), flush=True)
        if any(min(pair) == 0 for pair in coverage.values()):
            print(
                "Some tasks have no within-task outcome contrast. Check per-task validation before ranking.",
                flush=True,
            )
    cfg = Config(
        text_dim=meta["text_dim"],
        horizon=meta["horizon"],
        width=args.width,
        critic=args.critic,
    )
    if args.init:
        init = Bundle(args.init, "cpu")
        old = init.info
        if (
            old["mode"] != "bc"
            or args.mode != "joint"
            or (old["config"] | {"critic": cfg.critic}) != asdict(cfg)
            or old["holdout"] != meta["holdout"]
            or old["tasks"] != meta["tasks"]
            or old["text_model"] != meta["text_model"]
        ):
            raise ValueError(
                "Warm start requires BC with matching architecture, task split and text encoder"
            )
        # A verified correction may expand the demonstration set. Keep the BC input/output units.
        meta = dict(meta, stats=old["stats"])
        net = WAM(cfg, meta["stats"])
        net.load_state_dict(init.net.state_dict())
    else:
        net = WAM(cfg, meta["stats"], args.backbone)
    net.to(device)
    if verbose:
        print(
            json.dumps(
                dict(
                    model=asdict(cfg),
                    parameters=net.counts(),
                    data=meta["summary"],
                    training=args.mode,
                    device=str(device),
                    check_only=args.check,
                )
            ),
            flush=True,
        )
    return net, meta, data_hash, demo, measured


def resume(args, net, optim, data_hash, meta):
    """Verify provenance before accepting either weights or optimizer state."""
    out, cfg = args.out, net.cfg
    start = 0
    if args.resume:
        prev = Bundle(out, "cpu")
        state = torch.load(out / "resume.pt", map_location="cpu", weights_only=True)
        if (
            prev.info["config"] != asdict(cfg)
            or prev.info["data_hash"] != data_hash
            or prev.info["mode"] != args.mode
            or state["sha"] != prev.info["weights_sha256"]
        ):
            raise ValueError(
                "Resume requires the same model, training mode, dataset and optimizer checkpoint"
            )
        meta = dict(meta, stats=prev.info["stats"])
        net.load_state_dict(prev.net.state_dict())
        # Execution flags belong to the current runtime. In particular, AdamW
        # uses GPU step counters for a captured update and CPU counters on CPU.
        for saved, current in zip(
            state["optimizer"]["param_groups"], optim.param_groups, strict=True
        ):
            for flag in ("fused", "foreach", "capturable"):
                saved[flag] = current[flag]
        optim.load_state_dict(state["optimizer"])
        start = prev.info["step"]
        if start >= args.steps:
            raise ValueError("Increase --steps beyond the saved step")
    return start, meta


def _write_checkpoint(out, policy, state):
    info = publish(out, *policy)
    torch.save(dict(sha=info["weights_sha256"], optimizer=state), out / "resume.tmp")
    (out / "resume.tmp").replace(out / "resume.pt")


def checkpoint(args, net, optim, meta, vectors, step, data_hash, *, pool=None):
    policy = snapshot(
        net, meta, vectors, mode=args.mode, step=step, data_hash=data_hash
    )
    state = optim.state_dict()
    if pool is None:
        return _write_checkpoint(args.out, policy, state)
    # All AdamW moments and step counters must be independent of live GPU tensors.
    state["state"] = {
        i: {
            k: v.detach().to("cpu", copy=True) if isinstance(v, torch.Tensor) else v
            for k, v in item.items()
        }
        for i, item in state["state"].items()
    }
    return pool.submit(_write_checkpoint, args.out, policy, state)


def run(args):
    device = torch.device(args.device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    net, meta, data_hash, demo, measured = prepare_model(args, device)
    pos = batches(demo, args.batch, args.workers, device, args.seed)
    obs = (
        batches(measured, args.batch, args.workers, device, args.seed + 1)
        if measured is not None
        else None
    )

    if args.check:
        net.eval()
        with torch.inference_mode():
            x, m = next(pos), next(obs) if obs else None
            total, values = loss(net, x, m, args.weight)
            context = net.encode(x["rgb"], x["q"], x["text"])
            noise = torch.randn_like(x["action"][:, None].expand(-1, 4, -1, -1))
            proposals = net.propose(context, x["q"], noise)
            output = net.logits(context, x["q"], proposals)
            if not torch.isfinite(total) or not torch.isfinite(output).all():
                raise ValueError("Non-finite forward pass")
            print(
                "Forward only",
                tuple(proposals.shape),
                tuple(output.shape),
                "finite",
                values.isfinite().tolist(),
            )
        return

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if not args.resume and any(out.iterdir()):
        raise FileExistsError("Use a new --out directory or pass --resume")
    optim = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01
    )
    start, meta = resume(args, net, optim, data_hash, meta)
    if start:
        # A resumed fit draws a new permutation instead of replaying the first epoch.
        torch.manual_seed(args.seed + start)
        pos = batches(demo, args.batch, args.workers, device, args.seed + start)
        if measured is not None:
            obs = batches(
                measured, args.batch, args.workers, device, args.seed + start + 1
            )
    with (out / "settings.jsonl").open("a") as file:
        file.write(json.dumps(vars(args), default=str) + "\n")
    tic = time.monotonic()
    total_parts = torch.zeros(2, device=device)
    n = 0
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for step in range(start + 1, args.steps + 1):
        net.train()
        x, m = next(pos), next(obs) if obs else None
        optim.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            value, parts = loss(net, x, m, args.weight)
        value.backward()
        torch.nn.utils.clip_grad_norm_(
            net.parameters(), max_norm=1.0, error_if_nonfinite=True
        )
        optim.step()
        total_parts += parts
        n += 1
        save = step % args.interval == 0 or step == args.steps
        if save or step % 100 == 0 or step == start + 1:
            fm, bce = (total_parts / n).tolist()
            item = dict(
                step=step,
                flow=fm,
                bce=bce if measured is not None else None,
                elapsed_s=round(time.monotonic() - tic, 2),
            )
            total_parts.zero_()
            n = 0
            if save:
                item["validation"] = evaluate(
                    net,
                    args.data,
                    "val",
                    semantic=measured is not None,
                    batch_size=args.batch,
                    limit=args.val_limit,
                )
                checkpoint(args, net, optim, meta, demo.vectors, step, data_hash)
            line = json.dumps(item, allow_nan=False)
            with (out / "metrics.jsonl").open("a") as f:
                f.write(line + "\n")
            print(line, flush=True)


def parser(*, fast=False, description=__doc__):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data", type=Path, required=not fast)
    p.add_argument("--out", type=Path)
    p.add_argument("--mode", choices=["bc", "joint"], required=not fast, default="bc")
    p.add_argument(
        "--critic", choices=["full", "no_action", "no_image"], default="full"
    )
    if not fast:
        p.add_argument(
            "--device", default="cuda" if torch.cuda.is_available() else "cpu"
        )
    p.add_argument(
        "--backbone",
        type=Path,
        default=Path(torch.hub.get_dir()) / "checkpoints/resnet18-f37072fd.pth",
    )
    p.add_argument("--steps", type=int, default=10000)
    if not fast:
        p.add_argument("--batch", type=int, default=32, help="Examples per stream")
    p.add_argument(
        "--interval", type=int, default=1000, help="Validation and checkpoint interval"
    )
    p.add_argument("--val-limit", type=int, default=512, help="Per stream, 0 for all")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--width", type=int, default=192)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--weight", type=float, default=1.0)
    if not fast:
        p.add_argument(
            "--check",
            action="store_true",
            help="One inference pass, no optimizer and no checkpoint",
        )
    start = p.add_mutually_exclusive_group()
    start.add_argument("--init", type=Path, help="Warm-start from the BC run directory")
    start.add_argument(
        "--resume",
        action="store_true",
        help="Continue --out, resampling each example stream",
    )
    return p


def main():
    p = parser()
    args = p.parse_args()
    if not args.check and not args.out:
        p.error("Pass --out, or use --check for forward only")
    if (
        min(args.steps, args.batch, args.interval, args.weight, args.lr) <= 0
        or args.val_limit < 0
        or args.workers < 0
        or args.check
        and args.resume
    ):
        p.error("Invalid training arguments")
    run(args)


if __name__ == "__main__":
    main()
