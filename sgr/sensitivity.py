"""Paired input interventions on held-out HDF5 observations. No physics claims."""

import argparse
import copy
import csv
import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch

from XPolicyLab.utils.process_data import decode_image_bit
from .motor import ARMS, CAMERAS, wrist
from .transfer import flatten
from .world import OutcomeModel

VARIANTS = ("original", "repeat", "earlier_state", "held128", "empty128", "held40", "empty40")


def choose_pairs():
    """Select donors using paired contact outcomes, hand and joint proximity only."""
    with np.load("checkpoints/coin/predictions.npz") as d:
        mask = d["validation"] & (d["source"] == "sim")
        lifted = dict(zip(d["ids"][mask], d["held"][mask], strict=True))
    files = {
        int(p.stem.split("_")[-1]): p
        for name in ["trials", "reopen"]
        for p in Path("runs", name).glob("trial_*.npz")
    }
    donors = {}
    for i in sorted(lifted):
        if i % 4 >= 2 or not lifted[i] or lifted[i + 2]:
            continue
        with np.load(files[i]) as pos, np.load(files[i + 2]) as neg:
            if pos["hand"] != neg["hand"]:
                continue
            donors[i] = (
                int(pos["hand"]),
                np.stack([pos["first0_q"], neg["first0_q"]]),
                pos["first0"],
                neg["first0"],
            )
    with np.load("cache/demos.npz") as demos:
        for j, idx in enumerate(demos["id"]):
            if idx % 5 != 4:
                continue
            hand = int(demos["hand"][j])
            error, best = min(
                (np.mean((q - demos["first0_q"][j]) ** 2), i)
                for i, (h, q, _, _) in donors.items()
                if h == hand
            )
            _, _, positive, negative = donors.pop(best)
            row = dict(
                episode=int(idx),
                donor_held=int(best),
                donor_empty=int(best + 2),
                hand=hand,
                step=int(demos["up"][j]),
                joint_rms=float(np.sqrt(error)),
            )
            yield row, positive, negative


def observations(data, meta, positive, negative):
    path = data / ("episode_%07d.hdf5" % meta["episode"])
    t, h = meta["step"], meta["hand"]
    with h5py.File(path, "r") as f:

        def at(step):
            return {
                a + s: f["state/" + a + s + "s"][step].astype("f")
                for a in ARMS
                for s in ("_arm_joint_state", "_ee_joint_state")
            }

        obs = dict(
            vision={k: dict(color=decode_image_bit(f["vision/" + k + "/colors"][t])) for k in CAMERAS},
            state=at(t),
            task_instruction=f["instruction"][()].decode(),
        )
        early = at(t - 20)
    assert t >= 20 and all(v["color"].shape == (480, 640, 3) for v in obs["vision"].values())
    variants = [obs, copy.deepcopy(obs), dict(obs, state=early)]
    for width in (128, 40):
        for donor in (positive, negative):
            changed = copy.deepcopy(obs)
            centre, half = 320, width // 2
            changed["vision"][CAMERAS[h + 1]]["color"][208:336, centre - half : centre + half] = donor[
                64:192, 128 - half : 128 + half
            ]
            variants.append(changed)
    assert len(variants) == len(VARIANTS)
    return variants


def provider(folder):
    from XPolicyLab.policy.FastWAM.model import Model
    from web.policy import model_config

    os.environ.update(HF_HUB_OFFLINE="1", DIFFSYNTH_SKIP_DOWNLOAD="true")
    cfg = model_config(folder, dict(task="deposit_coin", policy="fastwam", seed=0), 0)
    assert not cfg["allow_dummy_policy"] and cfg["replan_steps"] == 24
    return Model(cfg)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x.astype(float)))))


def describe(meta, actions, scores):
    # N variants x 24 steps x 2 hands x 7 controls
    arm = actions[:, :, meta["hand"], :6]
    grip = actions[:, :, meta["hand"], 6]
    row = dict(meta)
    row.update(repeat_rms=rms(actions[0] - actions[1]), earlier_rms=rms(arm[0] - arm[2]))
    for i, key in enumerate(VARIANTS):
        row[key + "_carry"] = float(scores[i])
        row[key + "_max_grip"] = float(grip[i].max())
    for i, width in [(3, 128), (5, 40)]:
        row[f"arm_rms_{width}"] = rms(arm[i] - arm[i + 1])
        row[f"grip_rms_{width}"] = rms(grip[i] - grip[i + 1])
        row[f"paired_held_{width}"] = rms(arm[i] - arm[0])
        row[f"paired_empty_{width}"] = rms(arm[i + 1] - arm[0])
    return row


def report(rows):
    def get(key):
        return np.array([r[key] for r in rows])

    def percentiles(x):
        return np.percentile(x, [50, 95, 100]).tolist()

    d = dict(
        n=len(rows),
        variants=VARIANTS,
        horizon=24,
        percentiles=[50, 95, 100],
        repeat_rms=percentiles(get("repeat_rms")),
        earlier_rms=percentiles(get("earlier_rms")),
        donor_joint_rms=percentiles(get("joint_rms")),
        seed=0,
        original_held=int((get("original_carry") >= 0.5).sum()),
        original_keep_closed=int((get("original_max_grip") < 0.3).sum()),
    )
    for w in [128, 40]:
        a, b = get(f"held{w}_carry"), get(f"empty{w}_carry")
        x, y = get(f"held{w}_max_grip"), get(f"empty{w}_max_grip")
        d[f"width_{w}"] = dict(
            held_accepted=int((a >= 0.5).sum()),
            empty_accepted=int((b >= 0.5).sum()),
            switched_to_low=int(((a >= 0.5) & (b < 0.5)).sum()),
            switched_to_high=int(((a < 0.5) & (b >= 0.5)).sum()),
            mean_drop=float((a - b).mean()),
            arm_rms=percentiles(get(f"arm_rms_{w}")),
            grip_rms=percentiles(get(f"grip_rms_{w}")),
            original_to_held=percentiles(get(f"paired_held_{w}")),
            original_to_empty=percentiles(get(f"paired_empty_{w}")),
            held_closed=int((x < 0.3).sum()),
            empty_closed=int((y < 0.3).sum()),
            both_closed=int(((x < 0.3) & (y < 0.3)).sum()),
            closed_to_open=int(((x < 0.3) & (y >= 0.5)).sum()),
            open_to_closed=int(((x >= 0.5) & (y < 0.3)).sum()),
        )
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/sensitivity"))
    p.add_argument("--data", type=Path, default=Path(os.environ["SGR_DATA"]))
    p.add_argument("--inputs-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    root = Path("runs/sensitivity")
    root.mkdir(exist_ok=True, parents=True)
    net = OutcomeModel.load("checkpoints/coin")
    rows = []
    model = None
    for i, (meta, pos, neg) in enumerate(choose_pairs()):
        variants = observations(args.data, meta, pos, neg)
        scores = [float(net.predict(wrist(ob, meta["hand"]))[0]) for ob in variants]
        path = root / f"episode_{meta['episode']:03d}.npz"
        if args.inputs_only:
            print(meta["episode"], meta["donor_held"], np.round(scores, 2), flush=True)
            continue
        if path.exists() and args.resume:
            with np.load(path) as stored:
                np.testing.assert_allclose(scores, stored["scores"], atol=1e-6, rtol=0)
                assert meta == json.loads(str(stored["metadata"]))
                actions = stored["actions"]
        else:
            if path.exists():
                raise FileExistsError(f"Use --resume to keep {path}")
            if model is None:
                model = provider(root)
            cmds = []
            for ob in variants:
                model.reset()
                model.update_obs(ob)
                cmds.append(np.stack([flatten(c) for c in model.get_action()]))
            actions = np.stack(cmds).reshape(len(variants), 24, 2, -1)
            if not np.isfinite(actions).all():
                raise ValueError(f"Non-finite command at {meta}")
            np.savez(path, actions=actions, metadata=json.dumps(meta), scores=scores)
        rows.append(describe(meta, actions, scores))
        print("completed", i + 1, "repeat", rows[-1]["repeat_rms"], flush=True)
    if args.inputs_only:
        return
    assert len(rows) == 20 and len({r["episode"] for r in rows}) == 20
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = json.dumps(report(rows), indent=2, allow_nan=False)
    (args.out / "metrics.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
