"""Pair autonomous episodes with successful expert controls. Reject partial reports."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .data import training_example
from .fitcheck import read_demo, teacher
from .policy import Bundle
from .train import save


def matched(row, fixture):
    return (row["task"], row["source_demo"], row["seed"], row["layout"]) == (
        fixture["task"],
        f"episode_{fixture['demo']:07}",
        fixture["seed"],
        fixture["layout"],
    )


def compare_feedback(bundle, demo, replay, sentence, ep):
    rgb, q, a = demo
    x, y, actions = replay
    n = len(actions)
    if not np.array_equal(a[:n], actions):
        raise ValueError("Controls are not time-aligned")
    comparisons = {}
    for key, images, joints in [
        ("recorded", rgb, q),
        ("replay_q", rgb, y),
        ("replay_rgb", x, q),
        ("replay_both", x, y),
    ]:
        comparisons[key] = teacher(
            bundle, (images[:n], joints[:n], actions), sentence, ep, None
        )
    return dict(steps=n, tracking_mae=float(np.abs(q[:n] - y).mean()), **comparisons)


def summary(results):
    totals = {}
    for name in (
        "trained",
        "single",
        "tail",
        "same_feedback",
        "reanchor",
        "delta",
        "native",
    ):
        rows = [
            s["cases"][name] for s in results if s["eligible"] and name in s["cases"]
        ]
        totals[name] = dict(success=sum(r["success"] for r in rows), episodes=len(rows))
    return totals


def collect(args):
    meta = json.loads((args.base / "semantic.json").read_text())
    deployed = Bundle(args.checkpoint, args.device)
    digest = deployed.info["weights_sha256"]
    sources = [
        (path, json.loads(path.read_text()))
        for path in sorted(args.root.glob("*/*/s*_d0.json"))
    ]
    measurements = []
    train_split = None
    for scene in json.loads(Path("configs/fit_scenes.json").read_text()):
        task, number = scene["task"], scene["demo"]
        ep = training_example(meta, task, number)
        sentence = meta["sentences"][ep["text"]]
        demo = read_demo(SimpleNamespace(trace=None), ep)
        cases = {}
        scene_result = dict(
            task=task,
            episode=ep["id"],
            seed=scene["seed"],
            layout=scene["layout"],
            train_instruction=sentence,
            windows=ep["size"],
            steps=len(demo[1]),
            milestones=ep["events"],
            cases=cases,
        )
        for path, row in sources:
            if not matched(row, scene):
                continue
            if row["mode"] != "fitcheck" or row["steps"] < 1:
                raise ValueError(path)
            name = row["variant"]
            key = name
            case = {
                k: row[k]
                for k in (
                    "variant",
                    "steps",
                    "success",
                    "score",
                    "initial_rgb_mae",
                    "initial_q_max",
                    "queries",
                    "checkpoint",
                )
            }
            case["advances"] = [v["step"] for v in row["events"] if v["advanced"]]
            scene_result["native_instruction"] = row["native"]
            if name == "expert":
                if row["success"]:
                    replay = read_demo(SimpleNamespace(task=task, trace=path), ep)
                    scene_result["feedback"] = compare_feedback(
                        deployed, demo, replay, sentence, ep
                    )
            elif name in ("trained", "native"):
                if row["checkpoint"] != digest or row["instruction"] != (
                    sentence if name == "trained" else row["native"]
                ):
                    raise ValueError(f"Incorrect reference {path}")
            elif name != "delta":
                info = json.loads(
                    (args.root / "models" / name / "check.json").read_text()
                )
                if (
                    info["reference"] != digest
                    or info["checkpoint"] != row["checkpoint"]
                    or info["episode"] != ep
                    or row["instruction"] != sentence
                ):
                    raise ValueError(f"Incorrect model or demonstration {path}")
                cfg = info["options"]
                key = (
                    "reanchor"
                    if cfg.get("reanchor")
                    else "same_feedback"
                    if cfg["trace"]
                    else "tail"
                    if cfg["tail"]
                    else "single"
                )
                case["fit"] = {
                    k: cfg[k]
                    for k in ("steps", "seed", "batch", "lr", "tail", "no_dropout")
                }
                case["fit"].update(
                    replay=bool(cfg["trace"]),
                    reanchor=cfg.get("reanchor", 0.0),
                    min_live_pct=min(r["live_pct"] for r in info["memory"]),
                )
                case["teacher"] = info["after"]
                if key == "single":
                    if train_split is None:
                        train_split = info["train_split_before"]
                    scene_result["reference_teacher"] = info["before"]
            if key in cases:
                raise ValueError(f"Duplicate {path}")
            with np.load(path.with_suffix(".npz"), allow_pickle=False) as trace:
                commands = trace["action"]
                if len(commands) != row["steps"]:
                    raise ValueError(f"Wrong action count {path}")
                case["first_4_mae"] = float(np.abs(commands[:4] - demo[2][:4]).mean())
                t = ep["events"][0][0]
                if t < len(commands):
                    difference = np.abs(commands[t] - demo[2][t]).reshape(2, 7)
                    case["first_contact_arm_max_rad"] = float(difference[:, :6].max())
                if name == "delta":
                    u = np.arange(min(len(commands), len(demo[1])))
                    start = u // deployed.period * deployed.period
                    target = trace["q"][u // deployed.period] + (
                        demo[2][u] - demo[1][start]
                    )
                    clipped = np.clip(
                        target,
                        deployed.net.low.cpu().numpy(),
                        deployed.net.high.cpu().numpy(),
                    )
                    np.testing.assert_allclose(commands[u], clipped, rtol=0, atol=1e-6)
                    case["clipped_components"] = int(
                        np.count_nonzero(np.abs(clipped - target) > 1e-5)
                    )
                case["first_contact_command_mae"] = (
                    float(np.abs(commands[t] - demo[2][t]).mean())
                    if t < len(commands)
                    else None
                )
            cases[key] = case
        required = {"expert", "trained", "single"}
        if not required <= cases.keys():
            raise ValueError(f"Incomplete {task} {number}")
        scene_result["eligible"] = cases["expert"]["success"]
        measurements.append(scene_result)
    return dict(
        checkpoint=digest,
        train_split=train_split,
        summary=summary(measurements),
        scenes=measurements,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("cache/loop-dense"))
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/reactive"))
    p.add_argument("--root", type=Path, default=Path("runs/fit_check"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(1)
    report = collect(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, report)
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
