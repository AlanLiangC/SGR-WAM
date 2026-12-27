"""Offline-only audits. No pose, reward or future labels enter Policy.act."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from .actor import ContactActor
from .motor import ROOT
from .policy import Weights
from .train import dataset, scores
from .train_actor import evaluate, load


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quantiles(x):
    return np.percentile(x, [50, 95, 99], axis=0).tolist()


def swap_stats(model, examples, mask):
    """Replace only a narrow jaw strip with one from the matched other run.

    Labels are diagnostics of the originals only, not physical labels assigned
    to the composites. The opposite intervention replaces the background.
    """
    lookup = {int(examples.ids[i]): i for i in np.flatnonzero(mask)}
    pairs = [
        (i, lookup[k + 2])
        for k, i in lookup.items()
        if k % 4 < 2 and k + 2 in lookup and examples.held[i] and not examples.held[lookup[k + 2]]
    ]
    if not pairs:
        return {"n_pairs": 0}
    j, k = map(np.array, zip(*pairs, strict=True))
    a = examples.rgb[np.r_[j, k]].copy()
    b = examples.rgb[np.r_[k, j]].copy()

    def predict(crops):
        return torch.cat([model(y) for y in torch.from_numpy(crops).split(32)]).sigmoid().numpy()[:, 0]

    strip = np.s_[:, 64:192, 108:148]
    changed = a.copy()
    changed[strip] = b[strip]
    outside = b.copy()
    outside[strip] = a[strip]
    before = predict(a)

    def effect(img):
        after = predict(img)
        return {
            "n_flips": int(((before >= 0.5) != (after >= 0.5)).sum()),
            "mean_abs_change": float(np.abs(after - before).mean()),
        }

    return dict(
        n_pairs=len(j),
        n_swaps=2 * len(j),
        held_mean=float(before[: len(j)].mean()),
        missed_mean=float(before[len(j) :].mean()),
        joint_linf_rad=quantiles(np.abs(examples.q[j] - examples.q[k]).max(1)),
        jaw=effect(changed),
        outside=effect(outside),
        full=effect(b),
    )


@torch.inference_mode()
def check(args):
    torch.set_num_threads(1)
    data = dataset(args.demos, *args.rollouts)
    split = data.validation
    trials = split & (data.source == "sim")
    weights = Weights.load(args.checkpoint)
    model = weights.world
    pred = torch.cat([model(x) for x in torch.from_numpy(data.rgb).split(32)]).sigmoid().numpy()
    with np.load(args.checkpoint / "predictions.npz") as saved:
        for key in ["ids", "held", "label", "source", "action", "validation"]:
            np.testing.assert_array_equal(getattr(data, key), saved[key])
        drift = float(np.max(np.abs(pred - saved["pred"])))
        if drift > 0.001 or np.any((pred >= 0.5) != (saved["pred"] >= 0.5)):
            raise ValueError("Deployment scores disagree with train-time scores")
    tensors = load_file(ROOT / "checkpoints/Adaptive/model.safetensors")
    # Only for the hand-designed colour baseline; never installed in SGR.
    area = (
        torch.from_numpy(data.rgb[:, 259 - 144 : 325 - 144, 306 - 192 : 334 - 192])
        .permute(0, 3, 1, 2)
        .float()
    )
    support = F.conv2d(area, tensors["wrist.colour"][:5], tensors["wrist.bias"][:5])
    gold = support.clamp(0, 1).amin(1).sum((1, 2)).numpy() >= float(tensors["criterion"])
    counts = dict(
        action=sum(p.numel() for p in weights.decoder.head.parameters()),
        decoder=sum(
            p.numel() for k, p in weights.decoder.named_parameters() if not k.startswith("head.")
        ),
        wrist=sum(p.numel() for p in model.features.parameters()),
        readout=sum(p.numel() for p in model.readout.parameters()),
    )
    counts["total"] = sum(counts.values())
    counts["optimized"] = counts["action"] + counts["readout"]
    results = dict(
        parameters=counts, prediction_drift=drift, groups={}, swaps=swap_stats(model, data, trials)
    )
    for name, mask in [
        ("demo", split & ~trials),
        ("original", trials & (data.ids < 336)),
        ("reopen", trials & (data.ids >= 336)),
        ("sim", trials),
    ]:
        results["groups"][name] = {
            "carry_as_probe": scores(pred[:, 0], data.held, mask),
            "colour_probe": scores(gold.astype(float), data.held, mask),
            "carry": scores(pred[:, 0], data.label, mask & (data.action == 0)),
            "retry": scores(pred[:, 1], data.label, mask & (data.action == 1)),
            "carry_unheld": scores(pred[:, 0], data.label, mask & (data.action == 0) & ~data.held),
            "retry_unheld": scores(pred[:, 1], data.label, mask & (data.action == 1) & ~data.held),
        }
    if args.contacts:
        rgb, target, gap, ids = load(args.contacts)
        train_info = json.loads((args.checkpoint / "actor.json").read_text())
        if ids.min() <= train_info["last"]:
            raise ValueError("Contact audit requires a disjoint set of scenes")
        actor = ContactActor.load(args.checkpoint)
        valid = np.isfinite(gap)
        err = evaluate(actor, torch.from_numpy(rgb[valid]), torch.from_numpy(target[valid]))
        results["contacts"] = dict(
            n=int(valid.sum()),
            errors=quantiles(err),
            unstable=int((~valid).sum()),
            large_gap=int((valid & (gap >= 0.003)).sum()),
            quantiles=[50, 95, 99],
            columns=train_info["columns"],
        )
    times = []
    for i in np.tile(np.flatnonzero(trials), 4):
        start = time.perf_counter()
        model.predict(data.rgb[i])
        times.append(1000 * (time.perf_counter() - start))
    results["ms_cpu_1thread"] = dict(n=len(times), quantiles=[50, 95, 99], predict=quantiles(times))
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--demos", type=Path, default=Path("cache/demos.npz"))
    p.add_argument(
        "--rollouts", type=Path, nargs="+", default=[Path("runs/trials"), Path("runs/reopen")]
    )
    p.add_argument("--contacts", type=Path)
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/coin"))
    p.add_argument("--out", type=Path, default=Path("results/audit.json"))
    args = p.parse_args()
    report = check(args)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["parameters"], report["swaps"], report["ms_cpu_1thread"])


if __name__ == "__main__":
    main()
