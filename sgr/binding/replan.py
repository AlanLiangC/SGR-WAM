"""Second-observation diagnostics and audits of native paired rollouts."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from ..feedback.replan import LIVE, MATCH, TAGS
from ..large.vision import compact, encode, load_encoder, unpack
from .data import action_delta, split
from .evaluate import read, sha
from .generate import first_states, validation_images
from .model import BLOCKS, direction, project
from .outcomes import Hands, check, errors, publish, references, summary
from .refresh import CUT, Refresh, blend
from .report import counts, paired


def evidence(policy, task, groups, table, initial, current, q0, q):
    device = q.device
    # Evidence from both times must refer to the exact same training episodes.
    train = np.array(groups[task, 0])
    if not np.array_equal(train + CUT, groups[task, CUT]):
        raise ValueError("Training episode order changed")
    trace = torch.as_tensor(
        table[train[:, None] + np.arange(BLOCKS + 1), :14], device=device
    )
    delta = action_delta(trace[:, 0], trace[:, 1:], policy.norm["scale"])
    keys0 = [direction(net.action(delta)).T.contiguous() for net in policy.nets]
    first = policy.score(task, initial, q0, keys0)
    keys, targets = policy.bank[task]
    live = policy.score(task, current, q, keys)
    return first, live, targets


@torch.inference_mode()
def validate(source, device="cuda"):
    """Teacher-forced diagnostic only. Never tune the model on rollout labels."""
    policy = Refresh(source, device)
    meta = read(Path("cache/rt50/index.json"))
    groups, val, _ = split(meta)
    ids = [i for task in policy.tasks for i in val[task]]
    frames = [validation_images(meta, ids, device, tick=i) for i in (0, CUT)]
    table = np.load("cache/rt50/controls.npy", mmap_mode="r")
    hands = Hands()
    records = {}
    conflict = []
    at = 0
    for task in policy.tasks:
        rows = np.array(val[task]) + CUT
        if len(rows) < 2:
            raise ValueError("Within-task control needs at least two examples")
        q = torch.as_tensor(table[rows, :14], device=device)
        truth = table[rows + CUT, :14]
        target = np.stack([hands(u) for u in truth])
        sl = slice(at, at + len(rows))
        initial, current = (x[sl] for x in frames)
        other = current.roll(1, 0)
        donor = np.roll(target, 1, axis=0)
        arms = (
            np.abs(
                table[rows[:, None] + np.arange(-CUT, CUT + 1), :14].reshape(
                    len(rows), -1, 2, 7
                )[..., :6]
            ).max(axis=(1, 3))
            > 0.15
        )
        same = np.all(arms == np.roll(arms, 1, axis=0), axis=1)
        gap = np.linalg.norm(target - donor, axis=2).max(1) * 100
        q0 = torch.as_tensor(table[rows - CUT, :14], device=device)
        first, live, targets = evidence(
            policy, task, groups, table, initial, current, q0, q
        )
        # Only the first-frame score is used in the original open-loop plan.
        # Include a temperature-matched single-frame control for each product.
        for name, scores in {
            "open": first,
            "open_sharp": 2 * first,
            "live_sharp": 2 * live,
            "average_scores": (first + live) / 2,
            "sum_scores": first + live,
        }.items():
            cmd, _ = blend(q, scores, targets, policy.temperature)
            pred = np.stack([hands(u) for u in cmd[:, -1].cpu().numpy()])
            cm = np.linalg.norm(pred - target, axis=2).max(1) * 100
            records.setdefault(name, []).extend(cm.tolist())
        # Swap tokens after the visual encoder. The two regions can share context.
        for name, image in {
            "live": current,
            "initial": initial,
            "other": other,
            "other_q": current,
            "other_both": other,
            "initial_head_tokens": torch.cat(
                [initial[:, :, :16], current[:, :, 16:]], 2
            ),
            "initial_wrist_tokens": torch.cat(
                [current[:, :, :16], initial[:, :, 16:]], 2
            ),
            "other_head_tokens": torch.cat([other[:, :, :16], current[:, :, 16:]], 2),
            "other_wrist_tokens": torch.cat([current[:, :, :16], other[:, :, 16:]], 2),
        }.items():
            state = q.roll(1, 0) if name in ("other_q", "other_both") else q
            cmd, _ = policy.query(task, image, state)
            pred = np.stack([hands(u) for u in cmd[:, -1].cpu().numpy()])
            cm = np.linalg.norm(pred - target, axis=2).max(1) * 100
            records.setdefault(name, []).extend(cm.tolist())
            if name == "other_q":
                donor_cm = np.linalg.norm(pred - donor, axis=2).max(1) * 100
                conflict.extend(
                    zip(
                        same.tolist(),
                        gap.tolist(),
                        cm.tolist(),
                        donor_cm.tolist(),
                        strict=True,
                    )
                )
        at += len(rows)
    if len(ids) != 1375 or at != len(ids):
        raise ValueError("Changed validation split")
    result = {
        k: {
            "n": len(values),
            "median_cm": round(float(np.median(values)), 3),
            "within_5cm": int(np.sum(np.array(values) <= 5)),
            "over_20cm": int(np.sum(np.array(values) > 20)),
            "live_closer": int(np.sum(np.array(records["live"]) < np.array(values))),
        }
        for k, values in records.items()
    }
    # Same active arms and distinct expert goals. This is a synthetic mismatch.
    matched = [(a, b) for same, gap, a, b in conflict if same and gap >= 5]
    result["conflict"] = {
        "n": len(matched),
        "closer_to_image": sum(a < b for a, b in matched),
        "closer_to_joints": sum(a > b for a, b in matched),
    }
    return result


def verify(root, source, scene, trials, commands):
    """Verify equal observations before the intervention, not just equal RNG seeds."""
    name = f"{scene['task']}-{scene['start']}.npz"
    with np.load(source / "eval/attention" / name) as data:
        q, dz = data["q"][:4], data["dz"][:24]
    digests = set()
    for tag in TAGS:
        with np.load(root / "eval" / tag / name) as data:
            if not np.array_equal(q, data["q"][:4]) or not np.array_equal(
                dz, data["dz"][:24]
            ):
                raise ValueError(f"Physical prefix differs: {tag}/{name}")
        trial = trials[tag]
        event = trial["events"][3]
        observed = event["observed_rgb"]
        digests.add(observed)
        expected = observed if tag in LIVE else scene["rgb"]
        if event["input_rgb"] != expected or event["observed_q"] != sha(q[3]):
            raise ValueError(f"Observation mismatch: {tag}/{name}")
        if (
            tag in MATCH
            and len(commands[tag]) >= 48
            and sha(commands[tag][24:48]) != event["second"]
        ):
            raise ValueError(f"Replanned commands differ: {tag}/{name}")
        if any(
            e["retry"] or e["euler_steps"] != 10 * e["proposed"]
            for e in trial["events"]
        ):
            raise ValueError(f"Changed sampling: {tag}/{name}")
    if len(digests) != 1:
        raise ValueError(f"Different step-24 observations: {name}")
    return digests.pop()


def measure(root, source, path, hands):
    scene, demo, target = references(path, hands)
    trials, commands = {}, {}
    for tag in ("attention", "release"):
        trials[tag], commands[tag] = check(source, scene, tag)
    prefix = commands["attention"][:24]
    for tag in TAGS:
        trials[tag], commands[tag] = check(
            root, scene, tag, opener=prefix, handoff=48 if tag in MATCH else 24
        )
    rgb = verify(root, source, scene, trials, commands)
    # Match geometry at the last step every arm actually executed.
    end = min(48, *(len(cmd) for cmd in commands.values()))
    # Compare to the expert prefix backwards so exact ties use the latest target.
    past = np.stack([hands(c) for c in demo[:end][::-1]])
    rows = []
    for tag, cmd in commands.items():
        row = trials[tag]
        audit = row["events"][3]
        distances = np.linalg.norm(past - hands(cmd[end - 1]), axis=2).max(1) * 100
        rows.append(
            dict(
                task=scene["task"],
                start=scene["start"],
                seed=scene["seed"],
                tag=tag,
                success=int(row["success"]),
                steps=len(cmd),
                measured_step=end,
                closest_prefix_cm=round(float(distances.min()), 4),
                steps_back=int(distances.argmin()),
                **errors(hands, cmd[:end], demo, target),
                effective_demos=audit.get("effective_demos", ""),
                prefix_sha=sha(cmd[:24]),
                observed_rgb24=rgb if tag in TAGS else "",
                input_rgb24=audit.get("input_rgb", ""),
                q24=audit.get("observed_q", ""),
            )
        )
    return scene, rows, {t: trials[t] for t in TAGS}


@torch.inference_mode()
def replay_scores(root, source, device="cuda"):
    """Evaluate temporally combined scores on the actual policy states. No success labels."""
    policy = Refresh(source, device)
    meta = read(Path("cache/rt50/index.json"))
    groups, _, _ = split(meta)
    table = np.load("cache/rt50/controls.npy", mmap_mode="r")
    ids, initial, q0 = first_states(source, policy.tasks, device)
    encoder = load_encoder(device)
    out = {}
    for i, (task, start) in enumerate(ids):
        stem = f"{task}-{start}"
        trial = read(root / "eval/refresh" / (stem + ".json"))
        event = trial["events"][3]
        with np.load(root / "frames" / (stem + ".npz")) as data:
            rgb, state = data["rgb"], data["q"]
            if (str(data["prefix"]), sha(rgb), sha(state)) != (
                trial["prefix"],
                event["input_rgb"],
                event["observed_q"],
            ):
                raise ValueError(f"Replayed observation changed: {stem}")
        current = project(unpack(compact(encode(encoder, [rgb])))).float()
        q = torch.as_tensor(state, device=device)[None]
        sl = slice(i, i + 1)
        first, live, targets = evidence(
            policy, task, groups, table, initial[sl], current, q0[sl], q
        )
        # Use the original online inference runtime. A different PyTorch build
        # can change the bfloat16 image features and invalidate the byte check.
        old = np.load(source / "scenes/generation" / task / str(start) / "rgb.npy")
        stale = project(unpack(compact(encode(encoder, [old])))).float()
        repeated = policy.query(task, stale, q)[0][0].cpu().numpy()
        for k, scores in {
            "live": live,
            "open": first,
            "average_scores": (first + live) / 2,
        }.items():
            cmds = blend(q, scores, targets, policy.temperature)[0][0].cpu().numpy()
            out[f"{stem}/{k}"] = cmds
        out[f"{stem}/held"] = repeated
    np.savez(root / "decoder.npz", **out)


def geometry(root, source, scenes, archive, hands):
    distances = {}
    differences = []
    with np.load(root / "decoder.npz") as estimates:
        for scene, trials in zip(scenes, archive, strict=True):
            task, start = scene["task"], scene["start"]
            stem = f"{task}-{start}"
            for tag, key in (("refresh", "live"), ("held", "held")):
                predicted = estimates[f"{stem}/{key}"]
                actual = np.load(root / "eval" / tag / (stem + ".npy"))[24:48]
                if sha(predicted) != trials[tag]["events"][3][
                    "second"
                ] or not np.array_equal(predicted[: len(actual)], actual):
                    raise ValueError(f"Replay drift: {tag}/{stem}")
            original = np.load(source / "prefix/attention" / (stem + ".npy"))[24:48]
            differences.append(
                float(np.max(np.abs(original - estimates[f"{stem}/open"])))
            )
            target = hands(
                np.load(source / "scenes/generation" / task / str(start) / "plan.npy")[
                    47
                ]
            )
            for k in ("live", "held", "open", "average_scores"):
                cmd = original if k == "open" else estimates[f"{stem}/{k}"]
                cm = np.linalg.norm(hands(cmd[-1]) - target, axis=1).max() * 100
                distances.setdefault(k, []).append(float(cm))
    return {
        "identical_replays": 2 * len(scenes),
        "max_open_command_difference": max(differences),
        "geometry": {
            k: {
                "median_cm": round(float(np.median(x)), 3),
                "within_5cm": int(np.sum(np.array(x) <= 5)),
                "over_20cm": int(np.sum(np.array(x) > 20)),
            }
            for k, x in distances.items()
        },
    }


def report(root, source):
    paths = sorted((source / "scenes/generation").glob("*/*/scene.json"))
    if len(paths) != 100:
        raise ValueError("Expected all 100 paired starts")
    hands = Hands()
    scenes, rows, archive = [], [], []
    for p in paths:
        scene, items, clips = measure(root, source, p, hands)
        scenes.append(scene)
        rows.extend(items)
        archive.append(clips)
    blocks = [scenes[i : i + 2] for i in range(0, 100, 2)]
    if len({b[0]["task"] for b in blocks}) != 50 or not all(
        b[0]["task"] == b[1]["task"] and [s["start"] for s in b] == [1280000, 1280100]
        for b in blocks
    ):
        raise ValueError("Unexpected task pairing")
    groups = [frozenset(r["rgb"] for r in b) for b in blocks]
    bytag = {
        t: [r for r in rows if r["tag"] == t] for t in ("attention", "release", *TAGS)
    }
    hit = {
        t: np.array([r["success"] for r in rs], dtype=bool).reshape(-1, 2)
        for t, rs in bytag.items()
    }
    cm = {t: np.array([r["hand_cm"] for r in rs]) for t, rs in bytag.items()}
    origin = np.array([r["hand24_cm"] for r in bytag["attention"]])
    bands = [origin <= 2, (origin > 2) & (origin <= 5), origin > 5]
    metrics = {}
    for t, rs in bytag.items():
        metrics[t] = {
            **summary(rs),
            "success": int(hit[t].sum()),
            "finished_by_48": sum(r["steps"] <= 48 for r in rs),
            "median_closest_prefix_cm": round(
                float(np.median([r["closest_prefix_cm"] for r in rs])), 2
            ),
            "median_steps_back": float(np.median([r["steps_back"] for r in rs])),
            "by_opener_error_cm": [
                {
                    "n": int(b.sum()),
                    "success": int(hit[t].ravel()[b].sum()),
                    "vs_open": counts(hit[t].ravel()[b], hit["attention"].ravel()[b]),
                    "median_cm": round(float(np.median(cm[t][b])), 2),
                }
                for b in bands
            ],
        }
        if t in MATCH:
            metrics[t]["effective_demos"] = round(
                float(np.median([r["effective_demos"] for r in rs])), 2
            )
    pairs = (
        ("early", "stale"),
        ("refresh", "held"),
        ("early", "attention"),
        ("refresh", "attention"),
        ("early", "refresh"),
        ("early", "release"),
        ("refresh", "release"),
        ("stale", "attention"),
        ("held", "attention"),
    )
    comparisons = {}
    for a, b in pairs:
        comparisons[f"{a}-{b}"] = {
            **paired(hit[a], hit[b], groups),
            "closer": int((cm[a] < cm[b]).sum()),
            "farther": int((cm[a] > cm[b]).sum()),
            "within_5cm": paired(
                (cm[a] <= 5).reshape(-1, 2), (cm[b] <= 5).reshape(-1, 2), groups
            ),
        }
    baseline = read(source / "report.json")["measurements"]
    if any(
        metrics[t]["success"] != baseline[t]["success"]
        for t in ("release", "attention")
    ):
        raise ValueError("Reference results changed")
    out = {
        "format": "sgr-replan-1",
        "tasks": len(blocks),
        "layouts": len(paths),
        "new_rollouts": len(archive) * len(TAGS),
        "reference_rollouts": 2 * len(archive),
        "matched_through_48": sum(r["measured_step"] == 48 for r in bytag["attention"]),
        "rgb_changed": sum(
            r["observed_rgb24"] != s["rgb"]
            for r, s in zip(bytag["early"], scenes, strict=True)
        ),
        "temperature": read(source / "calibration.json")["temperature"]["attention"],
        "diagnostic": read(root / "diagnostic.json"),
        "on_policy": geometry(root, source, scenes, archive, hands),
        "measurements": metrics,
        "comparisons": comparisons,
    }
    (root / "report.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    with (root / "episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    publish(root, scenes, TAGS, archive)
    for t, m in metrics.items():
        print(t, m["success"], m["median_cm"], m["within_5cm"])
    for name, c in comparisons.items():
        print(name, c["wins"], c["losses"], c["interval"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/replan"))
    parser.add_argument("--source", type=Path, default=Path("runs/generation"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate", action="store_true")
    mode.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.root.resolve() == args.source.resolve():
        parser.error("Keep the source study separate")
    if args.replay:
        replay_scores(args.root, args.source)
    elif args.validate:
        args.root.mkdir(parents=True, exist_ok=True)
        result = validate(args.source)
        (args.root / "diagnostic.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        print(result)
    else:
        report(args.root, args.source)


if __name__ == "__main__":
    main()
