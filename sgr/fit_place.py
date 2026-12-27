"""Fit a second small readout for three final-placement choices on logged actions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from .placement import OFFSETS_MM, PHASE
from .placement_sim import digest, jobs_for, stem
from .report import write
from .train import scores
from .world import OutcomeModel


def extract(source, checkpoint, count):
    """Never feed metadata, scores, an arm choice or simulator state to the encoder."""
    spec = json.loads((source / "freeze.json").read_text())["spec"]
    if spec["mode"] != "collect" or spec["count"] < count:
        raise ValueError("Need enough collection trials")
    for key in ("actor", "world"):
        if spec[key] != digest(checkpoint / f"{key}.safetensors"):
            raise ValueError(f"Different {key} checkpoint")
    model = OutcomeModel.load(checkpoint)
    records, images = [], []
    for g, action, fault in jobs_for("collect", 0, 0, count):
        file = stem(source, "collect", 0, g, action, fault)
        info = json.loads(file.with_suffix(".json").read_text())
        if (
            info["policy"] != action
            or info["fault"] != fault
            or info["layout"] != g
            or info["seed"] != 0
            or info["actor"] != spec["actor"]
            or info["checkpoint"] != spec["world"]
            or info["success"] != (info["score"] == 100)
        ):
            raise ValueError(f"Inconsistent record {file}")
        decision = info["placement"]
        with np.load(file.with_suffix(".npz"), allow_pickle=False) as d:
            if decision is None:
                if info["decisions"][-1]["decision"] != "hold" or "placement" in d:
                    raise ValueError(f"Missing placement decision {file}")
                continue
            rgb = d["placement"]
            k = decision["step"]
            if (
                decision["choice"] != action
                or decision["offset_mm"] != OFFSETS_MM[action]
                or decision["scores"] is not None
                or rgb.shape != (256, 256, 3)
                or rgb.dtype != np.uint8
                or not rgb.any()
                or d["phase"][k] != decision["phase"]
                or k
                != np.flatnonzero(
                    d["phase"] >= PHASE + 16 * int(info["decisions"][0]["relay"])
                )[0]
            ):
                raise ValueError(f"Invalid training observation {file}")
            images.append(rgb)
        records.append((g, action, info["success"]))
    group, action, label = map(np.asarray, zip(*records, strict=True))
    with torch.inference_mode():
        features = torch.cat(
            [model.encode(x) for x in torch.from_numpy(np.stack(images)).split(64)]
        )
    return dict(x=features.numpy(), group=group, action=action, label=label)


def fit(x, action, label, train, steps=300, penalty=0.1):
    # Same estimator as the grasp check. Supervise only the executed option.
    features = x[train]
    chosen = torch.tensor(action[train], dtype=torch.long)
    target = torch.tensor(label[train], dtype=torch.float32)
    mean, scale = features.mean(0), features.std(0, unbiased=False).clamp_min(0.05)
    features = (features - mean) / scale
    head = torch.nn.Linear(x.shape[1], len(OFFSETS_MM))
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    optim = torch.optim.Adam(head.parameters(), lr=0.01)
    for _ in range(steps):
        logits = head(features).gather(1, chosen[:, None]).squeeze(1)
        loss = (
            F.binary_cross_entropy_with_logits(logits, target)
            + penalty * head.weight.square().sum()
        )
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
    with torch.no_grad():
        head.weight.div_(scale)
        head.bias.sub_(head.weight @ mean)
    return head.eval()


def evaluate(predictions, group, action, label, count):
    val = group % 5 == 4
    # The best fixed action is selected from training outcomes alone.
    prior = np.array([label[~val & (action == a)].mean() for a in range(3)])
    factual = predictions[np.arange(len(label)), action]
    top = np.argmax(predictions, axis=1)
    stats = dict(
        groups=count,
        assigned=3 * count,
        skipped_before_placement=3 * count - len(label),
        train=int((~val).sum()),
        validation=int(val.sum()),
        offsets_mm=list(OFFSETS_MM),
        train_success=prior.tolist(),
        best_fixed=int(prior.argmax()),
        validation_choice_count=np.bincount(top[val], minlength=3).tolist(),
        factual={},
        parameters=predictions.shape[1] * (1024 + 1),
    )
    for name, subset in [
        ("all", val),
        *((str(off), val & (action == i)) for i, off in enumerate(OFFSETS_MM)),
    ]:
        stats["factual"][name] = dict(
            wrist=scores(factual, label, subset),
            constant_per_action=scores(prior[action], label, subset),
        )
    # Separate resets, hence descriptive only. Use the same group for
    # comparison and require observations for all three options.
    comparisons = []
    for g in np.unique(group[val]):
        idx = np.flatnonzero(group == g)
        if len(idx) != 3:
            continue
        order = idx[np.argsort(action[idx])]
        scores_by_option = predictions[order].mean(0)
        selected = int(scores_by_option.argmax())
        comparisons.append([int(g), *label[order].astype(int).tolist(), selected])
    c = np.asarray(comparisons)
    if len(c):
        stats["group_diagnostic"] = dict(
            complete=len(c),
            correct_per_fixed=c[:, 1:4].sum(0).tolist(),
            selected=int(c[np.arange(len(c)), c[:, 4] + 1].sum()),
            any_success=int(c[:, 1:4].max(1).sum()),
        )
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("runs/place_train"))
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/coin"))
    p.add_argument("--out", type=Path, default=Path("checkpoints/place"))
    p.add_argument("--count", type=int, default=240)
    p.add_argument("--cache", type=Path, default=Path("cache/place.npz"))
    p.add_argument("--build", action="store_true")
    args = p.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(2)
    key = digest(args.checkpoint / "world.safetensors")
    if not args.cache.exists() or args.build:
        samples = extract(args.source, args.checkpoint, args.count)
        args.cache.parent.mkdir(exist_ok=True, parents=True)
        np.savez(args.cache, **samples, count=args.count, world=key)
    with np.load(args.cache, allow_pickle=False) as d:
        if d["world"].item() != key or d["count"].item() != args.count:
            raise ValueError("Different feature cache. Rebuild with --build.")
        x = torch.from_numpy(d["x"])
        group, action, label = d["group"], d["action"], d["label"]
    if (
        x.shape != (len(group), 1024)
        or len(action) != len(group)
        or not np.isfinite(x.numpy()).all()
    ):
        raise ValueError("Malformed placement feature cache")
    if not np.any(group % 5 == 4) or not np.any(group % 5 != 4):
        raise ValueError("Provide training and validation layouts")
    head = fit(x, action, label, group % 5 != 4)
    with torch.no_grad():
        pred = head(x).sigmoid().numpy()
    report = evaluate(pred, group, action, label, args.count)
    report["world"] = key
    args.out.mkdir(parents=True, exist_ok=True)
    save_file(head.state_dict(), args.out / "place.safetensors")
    report["head"] = digest(args.out / "place.safetensors")
    write(args.out / "train.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
