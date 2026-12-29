"""Train SGR feedback with full-corpus retention and jointly supervised physical outcomes."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from ..flow import RollingBuffer
from ..gpu import Memory
from ..large.data import read_latents, schedule
from ..large.train import digest, write
from ..large.vision import unpack
from ..transfer.train import memory
from . import RELEASE
from .model import ContactWAM
from .scenes import CONFIG, read


def release_data(cache, device, language=None):
    index = read(cache / "index.json")
    n = index["n"]
    if digest(cache / "controls.npy") != index["control_sha256"]:
        raise ValueError("Control table has changed")
    rows = np.load(cache / "controls.npy", mmap_mode="r")
    q = torch.as_tensor(rows[:, :14].copy(), device=device)
    action = torch.as_tensor(rows[:, 14:126].copy(), device=device).view(-1, 8, 14)
    ends = [e["start"] + e["n"] - 1 for e in index["episodes"]]
    valid = torch.ones(n, dtype=torch.long, device=device)
    valid[ends] = 0
    if language is not None:
        from safetensors import safe_open

        with safe_open(language, framework="pt", device="cpu") as reader:
            if reader.metadata()["index"] != digest(cache / "index.json"):
                raise ValueError("Wrong T5 index")
            words = reader.get_tensor("language").to(device)
        if tuple(words.shape) != (len(index["sentences"]), 4096):
            raise ValueError("Incomplete release prompts")
        ids = np.empty((n, 2), np.int64)
        for ep in index["episodes"]:
            ids[ep["start"] : ep["start"] + ep["n"]] = ep["text"]
        text = torch.from_numpy(ids).to(device)
    # The whole image bank remains in decoded form to avoid re-decoding
    # both endpoints on each update.
    bank = read_latents(index["episodes"], device, n, 0, decoded=True)

    def gather(idx):
        ok = valid.index_select(0, idx)
        batch = {
            "z": bank.index_select(0, idx),
            "q": q.index_select(0, idx),
            "u": action.index_select(0, idx),
            "has_next": ok,
            "future": bank.index_select(0, idx + ok),
        }
        if language is not None:
            batch["language"] = words[
                text[idx, torch.randint(2, idx.shape, device=device)]
            ]
        return batch

    return gather, index


def partition(tensors, key):
    return {k.split("/")[-1]: v for k, v in tensors.items() if k.startswith(key + "/")}


def balanced(tasks):
    count = torch.bincount(tasks)
    return count[tasks].float().rsqrt()


def sample(group, weights, size):
    i = torch.multinomial(weights, size, replacement=True)
    return {k: v.index_select(0, i) for k, v in group.items()}


def threshold(normal):
    """Least strict preset with no incorrect veto on the native calibration controls."""
    for p in (0.5, 0.75, 0.9, 0.97, 0.99, 0.999):
        if not (normal >= p).any():
            return p
    return 0.999


@torch.inference_mode()
def validate(net, z, groups, ordinary):
    net.eval()
    pair, retry, keep = [groups["val/" + k] for k in ("pair", "retry", "keep")]

    def risk(image, q, action, language=None):
        h = net.evidence(image, q, language)
        _, p, forecast = net.outcome(h, q, action)
        return ((p + forecast) * 0.5).sigmoid(), p.sigmoid(), forecast.sigmoid()

    with torch.autocast("cuda", dtype=torch.bfloat16):
        probs = risk(
            z[pair["z"].flatten()],
            pair["q"].repeat_interleave(2, 0),
            pair["u"].repeat_interleave(2, 0),
            pair["language"].repeat_interleave(2, 0) if net.language else None,
        )
        ok, miss = probs[0].view(-1, 2).unbind(1)
        p = risk(z[keep["z"]], keep["q"], keep["u"], keep.get("language"))[0]
        p0 = risk(
            ordinary["z"], ordinary["q"], ordinary["u"], ordinary.get("language")
        )[0]
        cut = threshold(torch.cat([ok, p]))
        start = retry["stage"] == 0
        q = retry["origin"][start]
        ref = retry["ref"][start]
        flow = RollingBuffer(net, torch.Generator(device="cuda").manual_seed(0), 0.25)
        errors = []
        for j in range(3):
            mask = retry["stage"] == j
            h = net.evidence(
                z[retry["z"][mask]],
                retry["q"][mask],
                retry["language"][mask] if net.language else None,
            )
            ctx = net.context(h, q, ref, retry["origin"][mask], retry["stage"][mask])
            cmd = q[:, None] + flow.update(ctx, q) * net.scale
            errors.append(
                ((cmd - retry["u"][start, j * 8 : j * 8 + 8]) / net.scale).abs().mean()
            )
            q = cmd[:, -1]
        mae = torch.stack(errors).mean()
        terminal = ((q - ref) / net.scale).abs().mean()
    paired = (ok < cut) & (miss >= cut)
    brier = 0.5 * (ok.square() + (1 - miss).square()).mean()
    penalty = (p >= cut).float().mean() + (p0 >= cut).float().mean()
    score = (1 - paired.float().mean()) + brier + 2 * penalty + mae + terminal
    result = {
        "score": float(score),
        "threshold": cut,
        "brier": float(brier),
        "pairs": len(ok),
        "paired": int(paired.sum()),
        "clear": int(pair["clear"].sum()),
        "paired_clear": int((paired & pair["clear"]).sum()),
        "false_native": int((p >= cut).sum()),
        "native": len(p),
        "false_release": int((p0 >= cut).sum()),
        "release": len(p0),
        "motion_mae": float(mae),
        "terminal_mae": float(terminal),
        "current_pair": int(((probs[1][::2] < cut) & (probs[1][1::2] >= cut)).sum()),
        "future_pair": int(((probs[2][::2] < cut) & (probs[2][1::2] >= cut)).sum()),
    }
    if hasattr(net, "branch") and "val/choice" in groups:
        choices = groups["val/choice"]
        if "outcomes" in choices:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                risk = net.crossed_risks(z, choices)
            observed = choices["outcomes"].float()
            gap = observed[:, :, 1] - observed[:, :, 0]
            benefit = risk[:, :, 0] - risk[:, :, 1]
            change = gap[:, 1] - gap[:, 0]
            right = benefit * gap > 0
            accuracy = right.sum() / gap.ne(0).sum().clamp_min(1)
            confidence = (risk.sigmoid() - (1 - observed)).square().mean().item()
            result.update(
                matched_states=len(gap),
                alternative_brier=confidence,
                rank_correct=int(right.sum()),
                rank_pairs=int(gap.ne(0).sum()),
                benefit_order=int(((benefit[:, 1] - benefit[:, 0]) * change > 0).sum()),
                benefit_comparisons=int(change.ne(0).sum()),
                opposite=int((gap[:, 0] * gap[:, 1] < 0).sum()),
                opposite_correct=int(
                    (right.all(1) & (gap[:, 0] * gap[:, 1] < 0)).sum()
                ),
            )
            result["score"] += 0.1 * (confidence + 1 - float(accuracy))
        else:
            result.update(validate_choices(net, z, choices))
            result["score"] += 0.1 * (
                result["alternative_brier"]
                + 1
                - result["repair_wins"] / max(1, result["repair_verified"])
            )
    if not math.isfinite(result["score"]):
        raise ValueError("Non-finite validation")
    net.train()
    return result


def validate_choices(net, z, choices):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        nominal, alt = net.risks(z, choices)
    good = choices["won"]
    rank = int(((nominal > alt) & good).sum())
    confidence = ((alt.sigmoid() - (~good).float()) ** 2).mean().item()
    return {
        "repair_wins": rank,
        "repair_verified": int(good.sum()),
        "alternatives": len(good),
        "alternative_brier": confidence,
        "spurious_repairs": int(((alt < 0) & ~good).sum()),
    }


def train(a):
    root = a.out
    root.mkdir(parents=True, exist_ok=True)
    if (root / "settings.json").exists():
        raise FileExistsError(root)
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0")
    monitor = Memory(device)
    info = read(a.data.with_suffix(".json"))
    if digest(a.data) != info["sha256"] or digest(CONFIG) != info["config"]:
        raise ValueError("Incorrect fork data")
    source = load_file(a.data, device="cuda:0")
    z = unpack(source.pop("latents"))
    groups = {k: partition(source, k) for k in info["train_examples"]}
    keys = ["train/pair", "train/keep", "train/retry"]
    if not a.no_auto:
        keys.append("train/auto")
    if a.choices:
        keys.append("train/choice")
    weights = {k: balanced(groups[k]["task"]) for k in keys}
    print("Loading release and paired controls", info["train_examples"], flush=True)
    gather, index = release_data(a.cache, device, a.language)
    net = ContactWAM(
        index["stats"],
        head=not a.wrist_only,
        choices=a.choices,
        language=a.language is not None,
    ).to(device, memory_format=torch.channels_last)
    lr = torch.tensor(a.lr, device=device)
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=lr,
        betas=(0.9, 0.95),
        fused=True,
        capturable=True,
        weight_decay=0.01,
    )
    params = sum(p.numel() for p in net.parameters())
    n = index["n"]
    per = math.ceil(n / a.batch)
    setup = {
        "data": info["sha256"],
        "controls": index["control_sha256"],
        "windows": n,
        "release": RELEASE,
        "tasks": index["tasks"],
        "stats": index["stats"],
        "seed": a.seed,
        "paired": a.contacts,
        "batch": a.batch,
        "steps_per_epoch": per,
        "head": not a.wrist_only,
        "autonomous": not a.no_auto,
        "choices": a.choices,
        "language": bool(a.language),
        "language_sha256": digest(a.language) if a.language else None,
        "supervision": info["train_examples"],
        "lr": a.lr,
        "min_epochs": a.min_epochs,
        "max_epochs": a.max_epochs,
        "parameters": params,
        "memory": memory(monitor),
    }
    print("Training", params, setup["memory"], flush=True)
    write(root / "settings.json", setup)
    slot = torch.empty(a.batch, dtype=torch.long, device=device)
    total = torch.zeros(7, device=device)

    def update():
        opt.zero_grad(set_to_none=True)
        sampled = {
            k.split("/")[-1]: sample(groups[k], weights[k], a.contacts) for k in keys
        }
        if not a.no_auto:
            sampled["autonomous"] = sampled.pop("auto")
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            loss, metrics = net(z, gather(slot), **sampled)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        torch._assert_async(
            norm.isfinite() & loss.isfinite(), "Non-finite contact gradient"
        )
        opt.step()
        total.add_(metrics)

    best, anchor, stale, step = math.inf, math.inf, 0, 0
    graph = None
    for epoch in range(1, a.max_epochs + 1):
        order = schedule(n, 1, a.batch, a.seed, epoch)[:, 0].cuda()
        begin = time.monotonic()
        rate = a.lr / (2 ** min(stale, 3))
        lr.fill_(rate)
        total.zero_()
        for i, ids in enumerate(order, 1):
            slot.copy_(ids)
            step += 1
            if step <= 6:
                update()
            else:
                if graph is None:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                        update()
                graph.replay()
            if i == 1 or i % 250 == 0 or i == per:
                metrics = dict(
                    zip(
                        (
                            "guard",
                            "world",
                            "flow",
                            "intent",
                            "anchor",
                            "value",
                            "release_fp",
                        ),
                        (total / i).tolist(),
                        strict=True,
                    )
                )
                sample_row = dict(
                    epoch=epoch,
                    step=step,
                    covered=min(n, i * a.batch),
                    lr=rate,
                    time=time.time(),
                    memory=memory(monitor),
                    windows_s=i * a.batch / (time.monotonic() - begin),
                    **metrics,
                )
                with (root / "metrics.jsonl").open("a") as fp:
                    fp.write(json.dumps(sample_row, allow_nan=False) + "\n")
                write(root / "progress.json", sample_row)
                print(
                    "Progress",
                    epoch,
                    i,
                    round(sample_row["windows_s"]),
                    metrics,
                    flush=True,
                )
        # The release probes are training-set regularization diagnostics only.
        val = validate(net, z, groups, gather(torch.arange(0, n, 379, device=device)))
        if val["score"] < anchor * 0.99:
            anchor, stale = val["score"], 0
        else:
            stale += 1
        folder = root / f"epoch-{epoch:02d}"
        folder.mkdir(exist_ok=True)
        path = folder / "policy.safetensors"
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()},
            path,
        )
        meta = dict(
            setup,
            epoch=epoch,
            step=step,
            weights_sha256=digest(path),
            format="sgr-feedback-v5" if a.language else "sgr-feedback-v3",
            prior="fastwam-384-release",
            validation=val,
            threshold=val["threshold"],
            threshold_age=8,
            noise_scale=0.25,
        )
        write(folder / "policy.json", meta)
        row = dict(path=folder.name, epoch=epoch, step=step, stale=stale, **val)
        with (root / "validation.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        if val["score"] < best:
            best = val["score"]
            write(root / "best.json", row)
        print("Validation", json.dumps(row), flush=True)
        if epoch >= a.min_epochs and stale >= 3:
            break
    write(
        root / "completed.json",
        {
            "epoch": epoch,
            "step": step,
            "time": time.time(),
            "reason": "plateau" if stale >= 3 else "epoch_cap",
            "best": read(root / "best.json"),
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache/rt50"))
    p.add_argument(
        "--data", type=Path, default=Path("cache/feedback/contact.safetensors")
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=127)
    p.add_argument("--wrist-only", action="store_true")
    p.add_argument("--no-auto", action="store_true")
    p.add_argument("--choices", action="store_true")
    p.add_argument(
        "--language", type=Path, help="Pooled T5 features indexed by release prompt"
    )
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--contacts", type=int, default=48)
    p.add_argument("--min-epochs", type=int, default=4)
    p.add_argument("--max-epochs", type=int, default=10)
    args = p.parse_args()
    if not 1 <= args.min_epochs <= args.max_epochs:
        p.error("Invalid schedule")
    with torch.cuda.stream(torch.cuda.Stream()):
        train(args)


if __name__ == "__main__":
    main()
