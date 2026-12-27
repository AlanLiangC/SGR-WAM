"""Compare readouts on the same fixed examples. No additional simulator training."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .refit import load
from .report import write
from .train import fit, metrics, scores


def gripper(samples, x):
    # Early pilot files lack this field. Never fill them with a ground-truth
    # label or assume a value. Match each control on the common subset.
    grip = np.full(len(x), np.nan, dtype="f")
    files = {
        int(p.stem.split("_")[1]): p
        for name in ["trials", "reopen"]
        for p in Path("runs", name).glob("trial_*.npz")
    }
    for j in np.flatnonzero(samples.source == "sim"):
        with np.load(files[samples.ids[j]]) as d:
            if "gripper" in d:
                grip[j] = np.asarray(d["gripper"]).item()
    available = np.isfinite(grip)
    subset = type(samples)(rgb=None, **{k: v[available] for k, v in vars(samples).items() if k != "rgb"})
    g = torch.from_numpy(grip[available, None])
    q = torch.from_numpy(subset.q)
    results = dict(
        available=int(available.sum()),
        unavailable=int(((samples.source == "sim") & ~available).sum()),
        train=int((~subset.validation).sum()),
        validation=int(subset.validation.sum()),
        observed_at_point_one=int(np.isclose(grip[available], 0.1).sum()),
    )
    for key, xx in [
        ("gripper", g),
        ("joint", q),
        ("joint_gripper", torch.cat([q, g], dim=1)),
        ("wrist", x[available]),
    ]:
        head = fit(xx, subset, ~subset.validation, 300)
        with torch.inference_mode():
            result = metrics(head(xx).sigmoid().numpy(), subset)
        result.pop("demo")
        results[key] = result
    return results


def cross_action(samples, x):
    train = ~samples.validation
    # Fit the same future event without telling the model which option ran.
    pooled = fit(x, replace(samples, action=np.zeros_like(samples.action)), train, 300)
    full = fit(x, samples, train, 300)
    first = fit(x, samples, train & ((samples.source == "demo") | (samples.ids < 336)), 300)
    with torch.inference_mode():
        unconditional = pooled(x).sigmoid()[:, 0].numpy()
        pred = full(x).sigmoid().numpy()
        before = first(x).sigmoid().numpy()
    with np.load("checkpoints/coin/predictions.npz") as saved:
        np.testing.assert_allclose(saved["pred"], pred, atol=1e-5, rtol=0)
    sim = (samples.source == "sim") & samples.validation
    selected = pred[np.arange(len(x)), samples.action]
    old = before[np.arange(len(x)), samples.action]
    result = {}
    for name, mask in [
        ("all", sim),
        ("carry", sim & (samples.action == 0)),
        ("retry", sim & (samples.action == 1)),
        ("retry_when_empty", sim & (samples.action == 1) & ~samples.held),
        ("initial_collection", sim & (samples.ids < 336)),
        ("additional_collection", sim & (samples.ids >= 336)),
    ]:
        result[name] = {
            k: scores(p, samples.label, mask)
            for k, p in (
                ("no_action", unconditional),
                ("use_carry_for_both", pred[:, 0]),
                ("delay_only", old),
                ("full", selected),
            )
        }
    # Each trial is used once. No labels are transferred between two trials.
    result["preference_when_only_one_viable"] = {}
    pairs = np.flatnonzero(sim & (samples.action == 0))
    assert np.array_equal(samples.ids[pairs] + 1, samples.ids[pairs + 1])
    same = samples.held[pairs] == samples.held[pairs + 1]
    different = samples.label[pairs] != samples.label[pairs + 1]
    m = pairs[same & different]
    # The two observations are separate resets. Count an ordering as consistent
    # only if both runs rank the viable option above the other.
    first_choice = pred[m, 0] > pred[m, 1]
    second_choice = pred[m + 1, 0] > pred[m + 1, 1]
    target = samples.label[m]
    result["preference_when_only_one_viable"] = dict(
        pairs=len(pairs),
        same_probe=int(same.sum()),
        same_probe_opposite_outcomes=len(m),
        carry_only=int(target.sum()),
        retry_only=int((~target).sum()),
        ordered_on_both=int(((first_choice == target) & (second_choice == target)).sum()),
    )
    return result


def main():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    samples, x = load(Path("cache/features.npz"))
    out = dict(outcome=cross_action(samples, x), state=gripper(samples, x))
    write(Path("results/controls.json"), out)
    print("Missing gripper", out["state"]["unavailable"])
    for key in ("gripper", "joint", "joint_gripper", "wrist"):
        print(key, out["state"][key]["carry_as_probe"])
    for k, v in out["outcome"].items():
        if "full" in v:
            print(k, {name: r["correct"] for name, r in v.items()})
        else:
            print(k, v)


if __name__ == "__main__":
    main()
