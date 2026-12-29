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
from .simulation.fitcheck import recorded_commands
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


def verify_playback(commands, expected, steps):
    """The only command allowed after a stream ends is its own final command."""
    if steps <= 0 or len(commands) != steps or not len(expected):
        raise ValueError("Truncated replay")
    if not np.array_equal(
        commands, expected[np.minimum(np.arange(steps), len(expected) - 1)]
    ):
        raise ValueError("Playback used a different command sequence")


def playback_batch(directory, scene, demo, models, cases):
    """Only 'closed_loop' may use current observations. Audit the applied commands."""
    playback = {}
    for key, (variant, checkpoint) in cases.items():
        label = variant if key in {"expert", "closed_loop"} else "recorded_" + variant
        path = (
            directory
            / scene["task"]
            / f"s{scene['seed']}_l{scene['layout']:03}_{label}_d0.json"
        )
        row = json.loads(path.read_text())
        if (
            not matched(row, scene)
            or row["variant"] != label
            or row["mode"] != "fitcheck"
            or row["checkpoint"] != checkpoint
        ):
            raise ValueError(f"Unmatched playback {path}")
        if key == "closed_loop":
            if not row["events"] or len(row["events"]) != (row["steps"] + 3) // 4:
                raise ValueError(f"Incomplete feedback {path}")
        else:
            expected = demo[2]
            if key != "expert":
                expected, digest = recorded_commands(
                    models / variant,
                    scene["task"],
                    row["source_demo"],
                    demo[2],
                    demo[1],
                )
                if digest != checkpoint:
                    raise ValueError(f"Wrong playback weights {path}")
            with np.load(path.with_suffix(".npz"), allow_pickle=False) as trace:
                verify_playback(trace["action"], expected, row["steps"])
        playback[key] = {
            k: row[k]
            for k in ("variant", "success", "steps", "score", "queries", "checkpoint")
        }
        if key not in {"expert", "closed_loop"}:
            error = np.abs(expected - demo[2]).reshape(-1, 2, 7)
            playback[key].update(
                arm_peak_rad=float(error[:, :, :6].max()),
                gripper_peak=float(error[:, :, 6].max()),
            )
    if not playback["expert"]["success"]:
        raise ValueError(f"Expert did not pass playback control for {directory}")
    return playback


def collect_audit(args, scene, cases, demo):
    name = cases["single"]["variant"]
    result = {}
    for label, suffix in (("repeat", ""), ("long", "long")):
        variant = name + suffix
        root = args.audit_root / "models" / variant
        panel = json.loads((root / "audit.json").read_text())
        check = json.loads((root / "check.json").read_text())
        cfg = check["options"]
        if (
            panel["reference"] != cases["single"]["checkpoint"]
            or panel["curve"][-1]["step"] != cfg["steps"]
            or panel["demo"] != check["episode"]["id"]
            or (label == "repeat" and cfg["steps"] != cases["single"]["fit"]["steps"])
        ):
            raise ValueError(f"Wrong source or incomplete repeat for {variant}")
        if label == "repeat":
            result.update(
                reference=panel["reference"],
                validation=panel["validation"],
                original=panel["original"],
            )
            streams = {
                k: (cases[k]["variant"], cases[k]["checkpoint"])
                for k in ("expert", "single", "tail")
                if k in cases
            }
            models = args.root / "models"
        else:
            if panel["validation"] != result["validation"]:
                raise ValueError("Validation set changed")
            streams = dict(
                expert=("expert", None),
                single=(variant, check["checkpoint"]),
                closed_loop=(variant, check["checkpoint"]),
            )
            models = args.audit_root / "models"
        playback = playback_batch(
            args.audit_root / (scene["tag"] + suffix), scene, demo, models, streams
        )
        result[label] = dict(
            checkpoint=check["checkpoint"],
            settings={
                k: cfg[k]
                for k in ("steps", "batch", "lr", "seed", "tail", "no_dropout")
            },
            teacher=check["after"],
            playback=playback,
            curve=[
                {k: v for k, v in x.items() if k != "val_each"} for x in panel["curve"]
            ],
            last_val_each=panel["curve"][-1]["val_each"],
        )
    return result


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
        if args.audit_root and scene_result["eligible"]:
            scene_result["audit"] = collect_audit(args, scene, cases, demo)
        measurements.append(scene_result)
    totals = summary(measurements)
    if args.audit_root:
        audits = [s["audit"] for s in measurements if s["eligible"]]
        for label, mode, key in (
            ("recorded_single", "repeat", "single"),
            ("recorded_long", "long", "single"),
            ("closed_loop_long", "long", "closed_loop"),
        ):
            totals[label] = dict(
                success=sum(a[mode]["playback"][key]["success"] for a in audits),
                episodes=len(audits),
            )
    return dict(
        checkpoint=digest,
        train_split=train_split,
        summary=totals,
        scenes=measurements,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("cache/loop-dense"))
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/reactive"))
    p.add_argument("--root", type=Path, default=Path("runs/fit_check"))
    p.add_argument(
        "--audit-root",
        type=Path,
        help="Optional repeat curves and recorded-prediction playbacks",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--snapshot-root", type=Path, help="Include freshly trained, same-stage trials"
    )
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(1)
    report = collect(args)
    if args.snapshot_root:
        from .snapshot_report import report as snapshot_report

        report["same_scene"] = snapshot_report(args.snapshot_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, report)
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
