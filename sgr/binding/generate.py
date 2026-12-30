"""Generate continuous motion from the first image. No access to target plans or outcomes."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from ..large.prepare import SHAPE, latent_file, latent_root
from ..large.vision import compact, unpack
from .data import action_delta, split
from .evaluate import SEEDS, read, sha, views
from .model import BLOCKS, PERIOD, Binding, direction, project

KINDS = ("direct", "match", "command", "coupled")
TEMPERATURES = (0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128)


def interpolate(q, knots):
    """Put all readouts on exactly the same 50 Hz execution grid."""
    left = torch.cat([q[:, None], knots[:, :-1]], 1)
    w = torch.arange(1, PERIOD + 1, device=q.device, dtype=q.dtype) / PERIOD
    return torch.lerp(
        left[:, :, None], knots[:, :, None], w[None, None, :, None]
    ).flatten(1, 2)


def average(scores, values, temperature):
    return (scores / temperature).softmax(-1) @ values


def validation_images(meta, starts, device, *, tick=0):
    episodes = {e["start"]: e for e in meta["episodes"]}
    base = latent_root()

    def frame(idx):
        e = episodes[idx]
        data = latent_file(base, e["id"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != e["sha256"]:
            raise ValueError("Invalid image cache")
        return np.frombuffer(data, dtype=np.uint16).reshape(-1, *SHAPE)[tick]

    with ThreadPoolExecutor(8) as pool:
        bank = np.stack(list(pool.map(frame, starts)))
    x = torch.from_numpy(bank).view(torch.bfloat16).to(device)
    return project(unpack(compact(x))).float()


def first_states(root, tasks, device):
    scenes = sorted((root / "scenes/generation").glob("*/*/scene.json"))
    rgb, q, ids = [], [], []
    for path in scenes:
        row = read(path)
        img = np.load(path.with_name("rgb.npy"))
        with np.load(path.with_name("initial.npz")) as data:
            joints = data["q"]
        if sha(img) != row["rgb"] or sha(joints) != row["initial"]["q"]:
            raise ValueError("Initial observations changed")
        rgb.append(img)
        q.append(joints)
        ids.append((row["task"], row["start"]))
    if ids != [(t, s) for t in sorted(tasks) for s in (1280000, 1280100)]:
        raise ValueError("Unexpected holdout set")
    return ids, views(root, rgb, device), torch.tensor(np.stack(q), device=device)


def load(root, signature, device):
    result = {}
    for kind in KINDS:
        result[kind] = []
        for seed in SEEDS:
            path = root / "models" / f"{kind}-{seed}"
            cfg = read(path / "done.json")
            if (cfg["variant"], cfg["seed"], cfg["index"], cfg["selection"]) != (
                kind,
                seed,
                signature,
                "nearest",
            ):
                raise ValueError("Model provenance mismatch")
            net = Binding(kind)
            net.load_state_dict(load_file(path / "model.safetensors"))
            result[kind].append(net.eval().to(device))
    return result


def predict(models, image, q, text, norm, bank):
    state = (q - norm["mean"]) / norm["std"]
    inputs = (image, text.expand(len(q), -1), state)
    forecast = {}
    for kind, pair in models.items():
        outputs = [net.policy(*inputs) for net in pair]
        forecast[kind] = torch.stack([o[-1] for o in outputs]).mean(0)
        if kind == "match":
            sims = [
                direction(o[1]) @ direction(net.action(bank)).T
                for o, net in zip(outputs, pair, strict=True)
            ]
            logits = torch.stack(sims).mean(0)
    distance = -torch.cdist(forecast["direct"], bank).square() / bank.size(1)
    return forecast, {"attention": logits, "projection": distance}


def evaluate(pred, truth, cuts):
    correct = []
    for sl in cuts:
        distances = torch.cdist(pred[sl], truth[sl])
        labels = torch.arange(len(distances), device=pred.device)
        correct.append(distances.argmin(1) == labels)
    return {
        "nearest": int(torch.cat(correct).sum()),
        "mse": float((pred - truth).square().mean()),
    }


def calibrate(models, root, meta, norm, groups, val, controls, device):
    tasks = meta["tasks"]
    ids = [i for t in tasks for i in val[t]]
    x = validation_images(meta, ids, device)
    preds, targets, cuts = {}, [], []
    banks = {}
    pos = 0
    for k, t in enumerate(tasks):
        train = groups[t, 0]
        if set(train) & set(val[t]):
            raise ValueError("Held-out demonstration in memory")
        q, bank = controls(train)
        vq, truth = controls(val[t])
        if not torch.equal(vq, q[: len(vq)]):
            raise ValueError("Unequal starting joints")
        banks[t] = bank
        sl = slice(pos, pos + len(vq))
        estimates, scores = predict(models, x[sl], vq, norm["text"][k], norm, bank)
        for kind, logits in scores.items():
            for tau in TEMPERATURES:
                estimates[f"{kind}/{tau}"] = average(logits, bank, tau)
        for key, arr in estimates.items():
            preds.setdefault(key, []).append(arr)
        targets.append(truth)
        cuts.append(sl)
        pos += len(vq)
    truth = torch.cat(targets)
    stats = {k: evaluate(torch.cat(v), truth, cuts) for k, v in preds.items()}

    def key(tag):
        return (-stats[tag]["nearest"], stats[tag]["mse"])

    chosen = {
        kind: min(TEMPERATURES, key=lambda tau: key(f"{kind}/{tau}"))
        for kind in ("projection", "attention")
    }
    for name, tau in chosen.items():
        stats[name] = stats[f"{name}/{tau}"]
    selected = min(("command", "coupled"), key=key)
    data = {
        "reference_count": len(truth),
        "validation": stats,
        "temperature": chosen,
        "motion_loss": selected,
        "memory_size": sum(len(b) for b in banks.values()),
        "trials": ["release", "direct", "match", selected, "projection", "attention"],
    }
    print(
        json.dumps({name: stats[name] for name in (*KINDS, *chosen)}),
        chosen,
        selected,
        flush=True,
    )
    (root / "calibration.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    return banks, chosen


def resources(root, device):
    """Load the same immutable controller inputs for decoding and independent CPU audit."""
    cache = Path("cache/rt50")
    meta = read(cache / "index.json")
    signature = hashlib.sha256((cache / "index.json").read_bytes()).hexdigest()
    models = load(root, signature, device)
    norm = load_file(root / "normalization.safetensors", device=device)
    groups, val, _ = split(meta)
    with (cache / "controls.npy").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != meta["control_sha256"]:
            raise ValueError("Incorrect action archive")
    table = torch.from_numpy(
        np.load(cache / "controls.npy", mmap_mode="r")[:, :14].copy()
    ).to(device)
    positions = torch.arange(1, BLOCKS + 1, device=device)

    def controls(indices):
        rows = torch.tensor(indices, device=device)
        return table[rows], action_delta(
            table[rows], table[rows[:, None] + positions], norm["scale"]
        )

    return meta, models, norm, groups, val, controls, table[0]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/generation"))
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()
    root = args.root
    device = "cuda"
    meta, models, norm, groups, val, controls, home = resources(root, device)
    banks, chosen = calibrate(models, root, meta, norm, groups, val, controls, device)
    if args.calibrate:
        return
    tasks = meta["tasks"]
    ids, x, q = first_states(root, tasks, device)
    if not torch.equal(q, home.expand_as(q)):
        raise ValueError("Holdout initial joints differ from training")
    out = root / "prefix"
    out.mkdir(exist_ok=True)
    support = torch.cat(list(banks.values())).view(-1, 14) * norm["scale"] + q[0]
    lo, hi = support.amin(0).minimum(q[0]), support.amax(0).maximum(q[0])
    for i, t in enumerate(sorted(tasks)):
        sl = slice(2 * i, 2 * i + 2)
        estimates, scores = predict(
            models, x[sl], q[sl], norm["text"][tasks.index(t)], norm, banks[t]
        )
        for kind, tau in chosen.items():
            estimates[kind] = average(scores[kind], banks[t], tau)
        for kind, value in estimates.items():
            knots = value.view(-1, BLOCKS, 14) * norm["scale"] + q[sl, None]
            commands = interpolate(q[sl], knots.clamp(lo, hi)).cpu().numpy()
            folder = out / kind
            folder.mkdir(exist_ok=True)
            for (_, s), cmd in zip(ids[sl], commands, strict=True):
                if not np.isfinite(cmd).all():
                    raise ValueError("Invalid generated motion")
                np.save(folder / f"{t}-{s}.npy", cmd)
    print("Published", len(ids), "prefixes per decoder")


if __name__ == "__main__":
    main()
