"""Recheck identities, controls, original observations and policy results before counting."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .dataset import TASKS
from .reset_data import contacts, resets


def read(path):
    return json.loads(path.read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checkpoint(folder):
    info = read(folder / "policy.json")
    if (
        info.get("benchmark") != "robotwin2"
        or digest((folder / "policy.safetensors").read_bytes())
        != info["weights_sha256"]
    ):
        raise ValueError(f"Incorrect model in {folder}")
    return info


def verify_episode(folder, mode, weights, source, initial, playback=None):
    r = read(folder / (mode + ".json"))
    if (
        r["mode"] != mode
        or r["checkpoint"] != weights
        or r["initial"] != source["initial"]
        or r["trace_sha256"] != source["trace_sha256"]
        or not 0 < r["steps"] <= source["max_steps"]
        or (not r["success"] and r["steps"] != source["max_steps"])
    ):
        raise ValueError(f"Incomplete or mismatched episode in {folder}")
    with np.load(folder / (mode + ".npz")) as z:
        for k in source["initial"]:
            np.testing.assert_array_equal(initial[k], z["reset_" + k], strict=True)
        action = z["action"]
        if action.shape != (r["steps"], 14) or not np.isfinite(action).all():
            raise ValueError("Invalid applied commands")
        if playback is not None:
            expected = playback[np.minimum(np.arange(len(action)), len(playback) - 1)]
            np.testing.assert_array_equal(action, expected)
            if r["decisions"] != 0:
                raise ValueError("Unexpected feedback on recorded playback")
        else:
            if (
                not len(z["q"])
                == len(z["rgb"])
                == r["decisions"]
                == (r["steps"] + 3) // 4
            ):
                raise ValueError("Expected live feedback every four commands")
            first = initial["rgb"] if mode == "snapshot" else z["fresh"]
            np.testing.assert_array_equal(first, z["rgb"][0], strict=True)
            np.testing.assert_array_equal(initial["q"], z["q"][0], strict=True)
            if r["input_rgb_sha256"] != digest(first.tobytes()):
                raise ValueError("Wrong initial camera observation")
            r["exact_initial_rgb"] = np.array_equal(initial["rgb"], first)
    return {
        k: v
        for k, v in r.items()
        if k not in ("trace_sha256", "checkpoint", "initial", "mode")
    }


def scene(root, path, models, fold, index):
    source = read(path)
    folder = path.parent
    task, seed = source["task"], source["seed"]
    trace = source["trace_sha256"]
    if (
        not source["expert_success"]
        or digest((folder / "expert.npz").read_bytes()) != trace
    ):
        raise ValueError(f"Invalid native control in {folder}")
    if (task, seed) != (folder.parent.name, int(folder.name)) or (
        (task, seed) in index
    ) != (fold == "train"):
        raise ValueError("Wrong scene split")
    if fold == "train" and ("train", trace) != index[task, seed]:
        raise ValueError("Training and evaluation used different examples")
    with np.load(folder / "initial.npz") as z:
        initial = dict(z)
    with np.load(folder / "expert.npz") as z:
        target, q = z["action"], z["q"]
        np.testing.assert_array_equal(z["rgb"][0], initial["rgb"])
        np.testing.assert_array_equal(q[:5], initial["control"])
        np.testing.assert_array_equal(q[0], initial["q"])
    if (
        any(digest(initial[k].tobytes()) != v for k, v in source["initial"].items())
        or digest(initial["rgb"].tobytes()) != source["rgb_sha256"]
    ):
        raise ValueError("Snapshot changed")
    row = dict(source)
    if (folder / "selection.json").exists():
        row["selection"] = read(folder / "selection.json")
    if fold == "train":
        model = root / "fit" / task
        fit = checkpoint(model)
        audit = read(model / "check.json")
        if (
            fit["trace_sha256"] != trace
            or fit["training"]["windows"] != len(q)
            or fit["weights_sha256"] != audit["checkpoint"]
            or audit["episode"]["split"] != "train"
            or source["instruction"] != fit["sentences"][audit["episode"]["text"]]
        ):
            raise ValueError("Unmatched single-scene training")
        with np.load(model / "after.npz") as z:
            np.testing.assert_array_equal(z["target"], target)
            np.testing.assert_array_equal(z["q"], q)
            pred = z["action"]
        row["fit"] = dict(
            checkpoint=fit["weights_sha256"],
            steps=fit["step"],
            teacher_mae=float(np.abs(target - pred).mean()),
            min_live_pct=min(m["live_pct"] for m in audit["memory"]),
        )
        for mode in ("snapshot", "fresh", "playback"):
            row["fit"][mode] = verify_episode(
                folder / "fit",
                mode,
                fit["weights_sha256"],
                source,
                initial,
                pred if mode == "playback" else None,
            )
        with (
            np.load(folder / "fit/snapshot.npz") as stored,
            np.load(folder / "fit/fresh.npz") as fresh,
        ):
            row["fit"]["same_live_trace"] = all(
                np.array_equal(stored[k], fresh[k]) for k in ("rgb", "q", "action")
            )
        if not row["fit"]["fresh"]["exact_initial_rgb"]:
            raise ValueError(
                "The live single-scene render differs from the training observation"
            )
    for label, model in models.items():
        row[label] = verify_episode(
            folder / label, "fresh", model["weights_sha256"], source, initial
        )
    if len({row[label]["input_rgb_sha256"] for label in models}) != 1:
        raise ValueError("Paired live renders do not match")
    return row


def verify_probe(folder, models, matched):
    out = folder / "matched" if matched else folder
    row = read(out / "probe.json")
    if (row["task"], row["seed"], row["budget"]) != (
        folder.parent.name,
        int(folder.name),
        80,
    ):
        raise ValueError("Wrong recovery probe")
    eligible = (
        row["normal"]["dz"] >= 0.02
        and row["miss"]["dz"] < 0.01
        and not row["continue_success"]
        and row["retry_success"]
    )
    if eligible != row["eligible"] or row["normal"]["state"] == row["miss"]["state"]:
        raise ValueError("Invalid intervention controls")
    if matched:
        plan = np.load(folder / "plan.npy")
        if digest(plan[: row["cut"]].tobytes()) != row["prefix_sha256"]:
            raise ValueError("Changed prefix")
        with np.load(folder / "expert.npz") as demo:
            np.testing.assert_array_equal(
                plan[: row["cut"]], demo["action"][: row["cut"]], strict=True
            )
            q = demo["q"][row["cut"]]
        if np.any(q[6::7] > 0.05):
            raise ValueError("Grippers did not close")
        for side in ("normal", "miss"):
            with np.load(out / (side + ".npz")) as obs:
                np.testing.assert_array_equal(q, obs["q"], strict=True)
                if row[side]["rgb"] != digest(obs["rgb"].tobytes()):
                    raise ValueError("Changed matched RGB")
        row["identical_q"] = True
    for label, model in models.items():
        for side in ("normal", "miss"):
            run = row[label][side]
            a = np.load(out / f"{label}_{side}.npy")
            if (
                run["checkpoint"] != model["weights_sha256"]
                or not 0 < run["steps"] <= row["budget"]
                or (not run["success"] and run["steps"] != row["budget"])
                or a.shape != (run["steps"], 14)
                or not np.isfinite(a).all()
            ):
                raise ValueError("Incomplete intervention rollout")
            if matched:
                run["first_gripper_commands"] = a[0, 6::7].tolist()
                run["max_gripper_command"] = float(a[:, 6::7].max())
                run["max_simultaneous_opening"] = float(a[:, 6::7].min(1).max())
    return row


def probe_summary(rows, models, matched):
    valid = [r for r in rows if r["eligible"]]
    summary = {"episodes": len(rows), "eligible": len(valid), "scenes": rows}
    for label, m in models.items():
        summary[label] = {
            side: sum(r[label][side]["success"] for r in valid)
            for side in ("normal", "miss")
        }
        if matched:
            threshold = m["config"]["threshold"]
            summary[label]["correct_pairs"] = sum(
                r[label]["normal_lift_p"] > threshold >= r[label]["miss_lift_p"]
                for r in valid
            )
            summary[label]["open_only_after_miss"] = sum(
                min(r[label]["miss"]["first_gripper_commands"]) >= 0.95
                and max(r[label]["normal"]["first_gripper_commands"]) <= 0.05
                for r in valid
            )
    return summary


def collect(root):
    models = {key: checkpoint(root / key) for key in ("joint", "observed")}
    if (root / "contact/policy.json").is_file():
        models["contact"] = checkpoint(root / "contact")
    settings = read(root / "joint/settings.json")
    base = Path(settings["options"]["base"]) / "semantic.json"
    meta = read(base)
    ix = {
        (e["task"], int(e["id"].split("_")[1])): (e["split"], e["trace_sha256"])
        for e in meta["episodes"]
        if e.get("backend") == "robotwin"
    }
    data = {}
    for split in ("train", "val"):
        eps = [e for e in meta["episodes"] if e["split"] == split]
        physical = list(resets(root / "dense", meta, split))
        labels = np.concatenate([x[-1][:, 1] for x in physical])
        data[split] = dict(
            offline=sum("number" in e for e in eps),
            native=sum("backend" in e for e in eps),
            demo_windows=sum(e["size"] for e in eps),
            reset_branches=len(physical),
            verified_retries=sum(x[0]["teacher"] for x in physical),
            positive=int((labels == 2).sum()),
            negative=int((labels == 1).sum()),
        )
    checks = {}
    if "contact" in models:
        pairs = list(contacts(root / "dense", meta))
        data["contact"] = dict(
            attempts=len(list((root / "dense/train").glob("*/*/contact/*/pair.json"))),
            verified=len(pairs),
            tasks={task: sum(row[0] == task for row in pairs) for task in TASKS},
            added_windows=sum(len(branch[0]) for pair in pairs for branch in pair[1:]),
        )
    for key, m in models.items():
        cfg = read(root / key / "settings.json")
        logs = [
            json.loads(line)
            for line in (root / key / "metrics.jsonl").read_text().splitlines()
        ]
        extra = data["contact"]["verified"] if key == "contact" else 0
        if (
            cfg["base_sha256"] != digest(base.read_bytes())
            or cfg["options"].get("paired_contact", False) != (key == "contact")
            or cfg["options"].get("known_effects_only", False) != (key != "joint")
            or m["training"].get("contact_pairs", 0) != extra
            or logs[-1]["step"] != cfg["options"]["steps"]
            or min((v for v in logs if "selection" in v), key=lambda v: v["selection"])[
                "step"
            ]
            != m["step"]
            or m["training"]["verified"] != data["train"]["verified_retries"] + extra
        ):
            raise ValueError(f"Invalid checkpoint selection in {key}")
        checks[key] = dict(
            weights=m["weights_sha256"],
            step=m["step"],
            steps=logs[-1]["step"],
            validation=m["validation"],
            training=m["training"],
            global_batch=cfg["options"]["batch"] * cfg["world"],
            parameters=cfg["parameters"],
            min_live_pct_per_gpu={
                str(initial["gpu"]): min(
                    [initial["live_pct"]]
                    + [
                        x["live_pct"]
                        for rec in logs
                        for x in rec["memory"]
                        if x["gpu"] == initial["gpu"]
                    ]
                )
                for initial in cfg["initial_memory"]
            },
            min_live_pct=min(
                x["live_pct"]
                for line in [{"memory": cfg["initial_memory"]}, *logs]
                for x in line["memory"]
            ),
            median_windows_s=float(
                np.median([line["windows_per_second"] for line in logs[1:]])
            ),
        )
    result = dict(
        benchmark="RoboTwin 2.0", suite="demo_clean", data=data, models=checks
    )
    for fold, count in (("train", 1), ("test", 3)):
        rows = []
        for task in TASKS:
            paths = sorted((root / "scenes" / fold / task).glob("*/expert.json"))
            if len(paths) != count:
                raise ValueError(f"Expected {count} {task} {fold} controls")
            rows.extend(scene(root, p, models, fold, ix) for p in paths)
        totals = {key: sum(r[key]["success"] for r in rows) for key in models}
        if fold == "train":
            totals.update(
                {
                    "fit_" + mode: sum(r["fit"][mode]["success"] for r in rows)
                    for mode in ("fresh", "snapshot", "playback")
                }
            )
        result[fold] = dict(episodes=len(rows), success=totals, scenes=rows)
    if (root / "confirm").exists():
        rows = []
        compared = {(r["task"], r["seed"]) for r in result["test"]["scenes"]}
        for task in TASKS:
            paths = sorted((root / "confirm/test" / task).glob("*/expert.json"))
            if len(paths) != 3:
                raise ValueError(f"Incomplete independent confirmation for {task}")
            for path, first in zip(paths, (960000, 960100, 960200), strict=True):
                r = scene(root, path, {"contact": models["contact"]}, "test", ix)
                selection = r["selection"]
                if (
                    selection["start"] != first
                    or not first <= r["seed"] < first + 80
                    or selection["seed"] != r["seed"]
                    or (task, r["seed"]) in compared
                    or [k for k, _ in selection["rejected"]]
                    != list(range(first, r["seed"]))
                ):
                    raise ValueError("Unexpected confirmation scene or skipped seed")
                rows.append(r)
        result["confirm"] = dict(
            episodes=len(rows),
            success={"contact": sum(r["contact"]["success"] for r in rows)},
            scenes=rows,
        )
    folders = sorted((root / "scenes/test/grab_roller").glob("*/expert.json"))
    for key in ("open", "matched"):
        matched = key == "matched"
        if not any(
            (p.parent / ("matched/probe.json" if matched else "probe.json")).is_file()
            for p in folders
        ):
            continue
        rows = [verify_probe(path.parent, models, matched) for path in folders]
        result.setdefault("intervention", {})[key] = probe_summary(
            rows, models, matched
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    output = collect(args.root)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    for fold in ("train", "test", "confirm"):
        if fold not in output:
            continue
        print(fold, output[fold]["success"], "of", output[fold]["episodes"])
    for mode, row in output.get("intervention", {}).items():
        print(mode, {k: row[k] for k in output["models"]}, "of", row["eligible"])
