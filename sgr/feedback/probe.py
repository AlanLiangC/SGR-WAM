"""Replay only calibration observations in FP32 and change one source of evidence at a time."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from ..large.train import digest, write
from ..large.vision import unpack
from .mix import checked
from .model import ContactWAM
from .scenes import read
from .train import partition


def other_task(batch):
    # Use another actual calibration instruction, deterministically from a different task.
    tasks = batch["task"]
    n = len(tasks)
    order = (torch.arange(n)[:, None] + torch.arange(1, n + 1)) % n
    different = tasks[order] != tasks[:, None]
    if not different.any(1).all():
        raise ValueError("At least two tasks are required")
    return order.gather(1, different.int().argmax(1, keepdim=True)).squeeze(1)


def scenarios(batch):
    yield "observed", batch
    yield (
        "other_instruction",
        dict(batch, language=batch["language"][other_task(batch)]),
    )
    if "intact" in batch:
        yield "same_image", dict(batch, z=batch["intact"])
        yield "swapped_images", dict(batch, z=batch["intact"], intact=batch["z"])
    else:
        yield "same_image", dict(batch, z=batch["z"][:, [0, 0]])
        yield "swapped_images", dict(batch, z=batch["z"].flip(1))


def grade_choice(pred, choice):
    labels = choice["outcomes"].int()
    gap = labels[:, :, 1] - labels[:, :, 0]
    diff = pred[:, :, 0] - pred[:, :, 1]
    opposite = gap.prod(-1) < 0
    right = diff * gap > 0
    return {
        "rank_correct": int(right.sum()),
        "rank_total": int((gap != 0).sum()),
        "both_correct": int((right.all(-1) & opposite).sum()),
        "opposite": int(opposite.sum()),
        "changes_preference": int((diff.prod(-1) < 0).sum()),
    }


@torch.inference_mode()
def measure(model, z, pairs, choice):
    meta = read(model / "policy.json")
    weights = model / "policy.safetensors"
    if digest(weights) != meta["weights_sha256"]:
        raise ValueError("Missing or changed weights")
    net = ContactWAM(
        meta["stats"], meta["head"], choices=meta["choices"], language=meta["language"]
    )
    net.load_state_dict(load_file(weights))
    net.eval()
    result = {}
    for name, b in scenarios(pairs):
        q = b["q"].repeat_interleave(2, 0)
        h = net.evidence(z[b["z"].flatten()], q, b["language"].repeat_interleave(2, 0))
        _, now, after = net.outcome(h, q, b["u"].repeat_interleave(2, 0))
        p = ((now + after) / 2).sigmoid().reshape(-1, 2)
        decision = p >= meta["threshold"]
        result[name] = {
            "pair_correct": int((~decision[:, 0] & decision[:, 1]).sum()),
            "pair_total": len(p),
            "intact_false": int(decision[:, 0].sum()),
            "empty_recall": int(decision[:, 1].sum()),
            "current_only": int(
                (
                    (now.sigmoid().view(-1, 2) >= meta["threshold"])
                    == torch.tensor([False, True])
                )
                .all(1)
                .sum()
            ),
            "brier": float(((p - torch.tensor([0.0, 1.0])) ** 2).mean()),
        }
    for name, b in scenarios(choice):
        prob = net.crossed_risks(z, b)
        result[name].update(grade_choice(prob, b))
    return {
        "weights": meta["weights_sha256"],
        "epoch": meta["epoch"],
        "threshold": meta["threshold"],
        "controls": result,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/generalization"))
    p.add_argument("--cache", type=Path, default=Path("cache/generalization"))
    args = p.parse_args()
    torch.set_num_threads(4)
    meta, data = checked(args.cache / "natural.safetensors")
    z = unpack(data.pop("latents")).float()
    pair, choice = [partition(data, "val/" + g) for g in ("pair", "choice")]
    for g in (pair, choice):
        g["language"] = g["language"].float()
    rows = {}
    for k in ("vision", "natural", "goal"):
        root = args.root / k
        best = read(root / "completed.json")["best"]["path"]
        rows[k] = measure(root / best, z, pair, choice)
        print(k, rows[k]["controls"]["observed"])
    write(args.root / "calibration.json", {"data": meta["sha256"], "results": rows})


if __name__ == "__main__":
    main()
