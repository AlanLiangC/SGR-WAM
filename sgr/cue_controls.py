"""Offline diagnostic. Can a present-state label or less localized view explain the result?"""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import interpolate

from .refit import load
from .report import write
from .train import dataset, fit, scores
from .world import OutcomeModel


def view(frames, variant):
    """Keep the encoder, feature dimension, and model input resolution identical."""
    y = frames.clone()
    mid = y[:, 64:192, 64:192]
    mean = y.new_tensor([124, 116, 104])
    if variant == "jaw_only":
        mid[:, :, :44] = mean
        mid[:, :, 84:] = mean
    elif variant == "outside_only":
        mid[:, :, 44:84] = mean
    elif variant == "wider":
        small = interpolate(
            frames.permute(0, 3, 1, 2).float(),
            size=(128, 128),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        mid.copy_(small.permute(0, 2, 3, 1).round().clamp(0, 255).byte())
    elif variant != "wrist":
        raise ValueError(variant)
    return y


@torch.inference_mode()
def features(net, images, variant):
    return torch.cat(
        [net.encode(view(x, variant)) for x in torch.from_numpy(images).split(32)]
    ).clone()


def first_events(folder):
    """The open policy continued in every case, including the initial misses."""
    images, labels, joints = [], [], []
    names = []
    for path in sorted(folder.glob("s*_open_*.json")):
        item = json.loads(path.read_text())
        a = item["decisions"][0]
        if a["decision"] != "carry":
            raise ValueError(path)
        with np.load(path.with_suffix(".npz")) as f:
            images.append(f["wrist0"])
            joints.append(f["q0"])
            labels.append(
                (a["held"], a["lift_60"], item["fault"] == "none", a["carry"])
            )
            names.append(path.stem)
    if len(images) != 240:
        raise ValueError("Need all 240 open-loop first lifts")
    return np.stack(images), np.asarray(labels), np.asarray(names), np.stack(joints)


def natural_fastwam():
    rgb, q, held = [], [], []
    for path in sorted(Path("runs/transfer").glob("s*_fastwam_open.json")):
        event = json.loads(path.read_text())["check"]
        if not event:
            continue
        with np.load(path.with_suffix(".npz")) as d:
            rgb.append(d["first0"])
            q.append(d["q"][event["step"]].reshape(2, 7)[:, :6].ravel())
            held.append(event["rise_mm"] >= 12.0)
    if len(rgb) != 32:
        raise ValueError("Need 32 natural first-lift observations")
    return np.stack(rgb), np.stack(q), np.asarray(held)


def main():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    samples = dataset(Path("cache/demos.npz"), Path("runs/trials"), Path("runs/reopen"))
    net = OutcomeModel.load(Path("checkpoints/coin"))
    data, full = load(Path("cache/features.npz"))
    for k in vars(data):
        if k != "rgb":
            np.testing.assert_array_equal(getattr(samples, k), getattr(data, k))
    obs, targets, names, q = first_events(Path("runs/main"))
    real, real_q, real_held = natural_fastwam()
    images = np.concatenate([obs, real])
    base_x = features(net, images, "wrist")
    held, future, natural = targets[:, :3].astype(bool).T
    train = ~data.validation
    valid = data.validation & (data.source == "sim")
    carry = valid & (data.action == 0)
    current = replace(data, label=data.held, action=np.zeros_like(data.action))
    output = {}
    for variant in (
        "wrist",
        "jaw_only",
        "outside_only",
        "wider",
        "wrist_and_joints",
        "held_label",
        "held_carry_subset",
    ):
        x = (
            full
            if variant
            in ("wrist", "wrist_and_joints", "held_label", "held_carry_subset")
            else features(net, samples.rgb, variant).clone()
        )
        using_hold = variant.startswith("held_")
        if variant == "wrist_and_joints":
            x = torch.cat((full, torch.from_numpy(data.q)), dim=1)
        mask = train & (data.action == 0) if variant == "held_carry_subset" else train
        head = fit(x, current if using_hold else data, mask, 300)
        with torch.no_grad():
            pred = head(x).sigmoid().numpy()
        record = dict(
            train=int(mask.sum()),
            probe=scores(pred[:, 0], data.held, valid),
            future_carry=scores(pred[:, 0], data.label, carry),
        )
        if not using_hold:
            factual = pred[np.arange(len(pred)), data.action]
            record["factual"] = scores(factual, data.label, valid)
        output[variant] = record
        with torch.inference_mode():
            test_x = (
                features(net, images, variant)
                if variant in ("wider", "jaw_only", "outside_only")
                else base_x
            )
            if variant == "wrist_and_joints":
                test_x = torch.cat(
                    (test_x, torch.from_numpy(np.concatenate([q, real_q]))), dim=1
                )
            prob = head(test_x).sigmoid()[:, 0].numpy()
            p = prob[: len(obs)]
            if variant == "wrist":
                np.testing.assert_allclose(p, targets[:, 3], rtol=1e-5, atol=1e-5)
            record["changes_vs_released"] = names[
                (p >= 0.5) != (targets[:, 3] >= 0.5)
            ].tolist()
            for key, m in [("none", natural), ("shallow", ~natural)]:
                record[key] = dict(
                    future_carry=scores(p, future, m), probe=scores(p, held, m)
                )
            record["fastwam_probe"] = scores(
                prob[len(obs) :], real_held, np.ones(len(real_held), bool)
            )
        print(
            variant,
            record["probe"]["correct"],
            record["future_carry"]["correct"],
            record.get("factual", {}).get("correct"),
            len(record.get("changes_vs_released", [])),
            flush=True,
        )
    write(Path("results/cue_controls.json"), output)


if __name__ == "__main__":
    main()
