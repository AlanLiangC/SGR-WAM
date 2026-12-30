"""Audit prefixes, compare commanded hand positions and count paired terminal outcomes."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
import yaml

from ..feedback import RELEASE
from .evaluate import read, sha
from .generate import first_states, predict, resources
from .report import paired


class Hands:
    """RoboTwin ALOHA forward kinematics for commanded targets, in the same robot frame."""

    def __init__(self):
        import pinocchio as pin

        folder = Path(os.environ["ROBOTWIN_ROOT"]) / "assets/embodiments/aloha-agilex"
        cfg = yaml.safe_load((folder / "config.yml").read_text())
        self.model = pin.buildModelFromUrdf(str(folder / cfg["urdf_path"]))
        self.data = self.model.createData()
        self.frames = [self.model.getFrameId(k) for k in cfg["move_group"]]
        self.joints = [
            self.model.joints[self.model.getJointId(n)].idx_q
            for arm in cfg["arm_joints_name"]
            for n in arm
        ]
        self.bias = (
            np.array(cfg["global_trans_matrix"])
            @ np.array(cfg["delta_matrix"])
            @ np.array([cfg["gripper_bias"], 0, 0])
        )
        self.pin = pin

    def __call__(self, command):
        q = self.pin.neutral(self.model)
        q[self.joints] = np.array(command).reshape(2, 7)[:, :6].ravel()
        self.pin.framesForwardKinematics(self.model, self.data, q)
        return np.stack([self.data.oMf[i].act(self.bias) for i in self.frames])


def check(root, scene, tag, *, opener=None, handoff=None):
    name = f"{scene['task']}-{scene['start']}"
    path = root / "eval" / tag / name
    trial = read(path.with_suffix(".json"))
    if any(
        scene[k] != trial[k]
        for k in ("seed", "rgb", "initial", "instruction", "start", "task", "limit")
    ):
        raise ValueError(f"Changed start {path}")
    if (
        trial["weights"],
        trial["branch"],
        trial["tag"],
        trial["pulse"],
        trial["delay"],
    ) != (RELEASE, "normal", tag, None, None):
        raise ValueError(f"Changed policy {path}")
    u = np.load(path.with_suffix(".npy"))
    if (sha(u), len(u)) != (trial["commands"], trial["steps"]) or len(u) > scene[
        "limit"
    ]:
        raise ValueError(f"Invalid command log {path}")
    if (
        not path.with_suffix(".mp4").is_file()
        or path.with_suffix(".mp4").stat().st_size < 1000
    ):
        raise ValueError("Missing video")
    if handoff is None:
        handoff = 0 if tag == "release" else 48
    if handoff:
        prefix = (
            opener
            if opener is not None
            else np.load(root / "prefix" / tag / (name + ".npy"))
        )
        if sha(prefix) != trial["prefix"] or not np.array_equal(
            prefix[: len(u)], u[: len(prefix)]
        ):
            raise ValueError(f"Prefix drift {path}")
    events = trial["events"]
    if [e["step"] for e in events] != list(range(0, len(u), 8)):
        raise ValueError("Missing control update")
    for e in events:
        generated = e["step"] < handoff
        if e.get("generated", False) != generated or e["proposed"] != (
            not generated and e["step"] % 24 == 0
        ):
            raise ValueError(f"Unexpected controller transition {path}")
    return trial, u


def references(path, hands):
    scene = read(path)
    demo = np.load(path.with_name("plan.npy"))
    if len(demo) < 48 or sha(demo) != scene["plan"]:
        raise ValueError("Invalid reference")
    return scene, demo[:48], hands(demo[47])


def errors(hands, commands, demo, target):
    # Evaluate both hands to also count moving an arm that should have stayed still.
    i = min(48, len(commands))
    if i != 48:
        target = hands(demo[i - 1])
    delta = hands(commands[i - 1]) - target
    return {
        "hand_cm": round(float(np.linalg.norm(delta, axis=1).max() * 100), 4),
        "hand24_cm": round(
            float(
                np.linalg.norm(
                    hands(commands[min(i, 24) - 1]) - hands(demo[min(i, 24) - 1]),
                    axis=1,
                ).max()
                * 100
            ),
            4,
        ),
        "joint_mae": round(float(np.abs(commands[:i] - demo[:i]).mean()), 6),
    }


def summary(rows):
    x = np.array([r["hand_cm"] for r in rows])
    return {
        "median_cm": round(float(np.median(x)), 2),
        "median24_cm": round(float(np.median([r["hand24_cm"] for r in rows])), 2),
        "mean_cm": round(float(np.mean(x)), 2),
        "p90_cm": round(float(np.quantile(x, 0.9)), 2),
        "within_5cm": int((x <= 5).sum()),
        "over_20cm": int((x > 20).sum()),
        "joint_mae": round(float(np.mean([r["joint_mae"] for r in rows])), 5),
    }


@torch.inference_mode()
def memory_controls(root, cal, hands, paths):
    """Replay the original CUDA decoder. Compare with top-1 and a within-task view swap."""
    meta, models, norm, groups, val, controls, _ = resources(root, "cuda")
    tasks = meta["tasks"]
    ids, x, q = first_states(root, tasks, "cuda")
    result = {}
    for name, tau in cal["temperature"].items():
        density, top, swapped, original, same, discrepancies = [], [], [], [], [], []
        for k, task in enumerate(sorted(tasks)):
            sl = slice(2 * k, 2 * k + 2)
            train = groups[task, 0]
            if set(train).intersection(val[task]):
                raise ValueError("Validation episode in dictionary")
            _, bank = controls(train)
            _, logits = predict(
                models, x[sl], q[sl], norm["text"][tasks.index(task)], norm, bank
            )
            weights = (logits[name] / tau).softmax(1)
            density.extend((1 / weights.square().sum(1)).tolist())
            blend = (
                (weights @ bank).view(2, 6, 14) * norm["scale"] + q[sl, None]
            ).cpu()
            best = (
                bank[weights.argmax(1)].view(2, 6, 14) * norm["scale"] + q[sl, None]
            ).cpu()
            targets, arms = [], []
            for i, (_, s) in enumerate(ids[sl]):
                scene, demo, target = references(paths[2 * k + i], hands)
                if (scene["task"], scene["start"]) != (task, s):
                    raise ValueError("Evidence order changed")
                recorded = np.load(root / "prefix" / name / f"{task}-{s}.npy")[7::8]
                discrepancies.append(float(np.max(np.abs(recorded - blend[i].numpy()))))
                targets.append(target)
                arms.append(
                    (
                        np.abs(demo.reshape(-1, 2, 7)[:, :, :6]).max((0, 2)) > 0.15
                    ).tolist()
                )
            same.extend([arms[0] == arms[1]] * 2)
            for i, target in enumerate(targets):
                for records, knots in (
                    (original, blend[i]),
                    (top, best[i]),
                    (swapped, blend[1 - i]),
                ):
                    diff = hands(knots[-1].numpy()) - target
                    records.append(float(np.linalg.norm(diff, axis=1).max() * 100))
        if max(discrepancies) > 1e-5:
            raise ValueError(f"Decoder and archive disagree by {max(discrepancies)}")
        result[name] = {
            "median_effective_examples": round(float(np.median(density)), 2),
            "median_blend_cm": round(float(np.median(original)), 2),
            "median_top1_cm": round(float(np.median(top)), 2),
            "median_swapped_cm": round(float(np.median(swapped)), 2),
            "same_arm_count": sum(same),
            "same_arm_median_cm": round(float(np.median(np.array(original)[same])), 2),
            "same_arm_swapped_cm": round(float(np.median(np.array(swapped)[same])), 2),
            "max_replay_difference": max(discrepancies),
        }
    return result


def publish(root, scenes, labels, trials):
    directory = root / "dashboard"
    directory.mkdir(exist_ok=True)
    records = []
    for scene, trials_for_scene in zip(scenes, trials, strict=True):
        stem = f"{scene['task']}-{scene['start']}"
        clips = {
            tag: {
                "success": row["success"],
                "steps": row["steps"],
                "clip": f"motion-{tag}--{stem}",
            }
            for tag, row in trials_for_scene.items()
        }
        records.append(
            {
                "task": scene["task"],
                "seed": scene["seed"],
                "start": scene["start"],
                "prompt": scene["instruction"],
                "clips": clips,
            }
        )
    data = {"format": "sgr-motion-1", "labels": labels, "records": records}
    tmp = directory / "motion.partial"
    tmp.write_text(json.dumps(data, allow_nan=False) + "\n")
    tmp.replace(directory / "motion.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/generation"))
    parser.add_argument("--prefix-only", action="store_true")
    args = parser.parse_args()
    root = args.root
    cal = read(root / "calibration.json")
    tags = cal["trials"]
    paths = sorted((root / "scenes/generation").glob("*/*/scene.json"))
    if len(paths) != 100:
        raise ValueError("Missing scenes")
    fk = Hands()
    scenes, archive, rows = [], [], []
    for p in paths:
        scene, ref, target = references(p, fk)
        scenes.append(scene)
        trials = {}
        for tag in tags:
            if args.prefix_only:
                if tag == "release":
                    continue
                u = np.load(
                    root / "prefix" / tag / f"{scene['task']}-{scene['start']}.npy"
                )
                record = {}
            else:
                trial, u = check(root, scene, tag)
                trials[tag] = trial
                record = {"steps": len(u), "success": int(trial["success"])}
                # Position errors describe the scheduled prefix even when the
                # native judge ends execution early. Never pad an actual episode.
                if tag != "release" and len(u) < 48:
                    u = np.load(
                        root / "prefix" / tag / f"{scene['task']}-{scene['start']}.npy"
                    )
            rows.append(
                {
                    "task": scene["task"],
                    "start": scene["start"],
                    "seed": scene["seed"],
                    "tag": tag,
                    **errors(fk, u, ref, target),
                    **record,
                }
            )
        archive.append(trials)
    bytag = {
        t: [r for r in rows if r["tag"] == t]
        for t in tags
        if not args.prefix_only or t != "release"
    }
    metrics = {t: summary(rs) for t, rs in bytag.items()}
    controls = memory_controls(root, cal, fk, paths)
    if args.prefix_only:
        print(json.dumps({"metrics": metrics, "controls": controls}, indent=2))
        return
    blocks = [scenes[i : i + 2] for i in range(0, len(scenes), 2)]
    if not all(
        group[0]["task"] == group[1]["task"]
        and [r["start"] for r in group] == [1280000, 1280100]
        for group in blocks
    ):
        raise ValueError("Unexpected pairing")
    groups = [frozenset(s["rgb"] for s in group) for group in blocks]
    hit = {
        t: np.array([r["success"] for r in rs], dtype=bool).reshape(-1, 2)
        for t, rs in bytag.items()
    }
    for t, mat in hit.items():
        metrics[t]["success"] = int(mat.sum())
        metrics[t]["min_steps"] = min(r["steps"] for r in bytag[t])
        metrics[t]["finished_by_48"] = sum(r["steps"] <= 48 for r in bytag[t])
        err = np.array([r["hand_cm"] for r in bytag[t]])
        metrics[t]["success_by_distance"] = [
            {"trials": int(b.sum()), "success": int(mat.flatten()[b].sum())}
            for b in (err <= 2, (err > 2) & (err <= 5), err > 5)
        ]
    comparisons = {
        t: {ref: paired(mat, hit[ref], groups) for ref in tags if ref != t}
        for t, mat in hit.items()
    }
    hand_hit = {
        t: np.array([r["hand_cm"] <= 5 for r in rs]).reshape(-1, 2)
        for t, rs in bytag.items()
    }
    targeting = {
        t: paired(hand_hit["attention"], mat, groups)
        for t, mat in hand_hit.items()
        if t != "attention"
    }
    training = {}
    for path in sorted((root / "models").glob("*/done.json")):
        m = read(path)
        training[path.parent.name] = {
            "epoch": m["selected"],
            "epochs": len(m["history"]),
            "parameters": m["params"],
            "minimum_active": min(r["active_fraction"] for r in m["history"]),
        }
    out = {
        "format": "sgr-generation-1",
        "tasks": len(blocks),
        "layouts": len(paths),
        "rollouts": len(rows),
        "training": training,
        "calibration": cal,
        "controls": controls,
        "measurements": metrics,
        "within_5cm_comparisons": targeting,
        "comparisons": comparisons,
    }
    (root / "report.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    with (root / "episodes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    publish(root, scenes, tags, archive)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
