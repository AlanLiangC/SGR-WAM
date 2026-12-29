"""Matched camera/control probes and native full episodes. No simulator feedback to the policy."""

import argparse
import json
from pathlib import Path
import time
import numpy as np

from ..large.evaluate import archived, fresh_scene, run
from ..large.replay import video
from ..robotwin.policy_client import worker
from ..robotwin.scene import heights, save
from ..robotwin.simulator import init, setup
from .contact import readback, teacher_of


def read(path):
    return json.loads(path.read_text())


def record(stem, row, cmd, frames):
    row.update(
        time=time.time(),
        first_gripper_commands=cmd[0, 6::7].tolist(),
        interventions=sum(e.get("retry", False) for e in row["events"]),
    )
    np.save(stem.with_suffix(".npy"), cmd)
    video(stem.with_suffix(".mp4"), frames, 6.25)
    save(stem.with_suffix(".json"), row)
    print(
        "Rollout",
        stem.name,
        row["success"],
        row["steps"],
        row["interventions"],
        flush=True,
    )


def rephrase(prompt, split):
    prefix = "Please " if split == "dev" else "Your next task is to "
    return prefix + prompt[:1].lower() + prompt[1:]


def branches(root, task, split):
    # Predeclare one intervention per seed. No filtering by outcome of any policy.
    source = (
        "late"
        if task in ("lift_pot", "pick_dual_bottles", "pick_diverse_bottles")
        else "contacts"
    )
    yield from sorted((root / source / split / task).glob("*/pair.json"))


def done(stem, weights):
    path = stem.with_suffix(".json")
    if path.is_file():
        row = read(path)
        if row["weights"] != weights:
            raise ValueError("Output belongs to another policy")
        if not stem.with_suffix(".mp4").is_file() or np.load(
            stem.with_suffix(".npy")
        ).shape != (row["steps"], 14):
            raise ValueError(f"Missing replay or action data for {stem}")
        return True
    return False


def pairs(root, out, path, request, weights, split, robot, nominal=None):
    pair = read(path)
    task, seed = pair["task"], pair["seed"]
    if not pair["paired"]:
        return robot
    env = setup(task, seed, robot)
    try:
        folder = root / "expert/train" / task / str(seed)
        original, metadata = archived(env, folder, task, seed)
        if metadata["control"] != pair["control"]:
            raise ValueError("Changed control")
        if split == "start":
            stem = out / f"{task}-{seed}"
            if not done(stem, weights):
                row, cmd, frames = run(
                    env, request, rephrase(original, "test"), weights
                )
                row.update(task=task, seed=seed, branch="full", **metadata)
                if nominal:
                    row["nominal"] = nominal
                record(stem, row, cmd, frames)
            return env.robot
        prompt = rephrase(original, split)
        with np.load(path.parent / "snapshots.npz") as z:
            for name in ("normal", "miss"):
                stem = out / f"{task}-{seed}-{name}"
                if done(stem, weights):
                    continue
                _, initial = readback(env, (z[name].tobytes(), z["q"]), z["base"])
                if initial != pair[name]:
                    raise ValueError(f"Changed takeover {path}: {initial}")
                row, cmd, frames = run(env, request, prompt, weights, budget=160)
                row.update(
                    task=task,
                    seed=seed,
                    branch=name,
                    initial=initial,
                    source=str(path.relative_to(root)),
                    teacher=teacher_of(pair),
                    control=pair["control"],
                    prefix=pair["prefix_sha256"],
                    normal_control=pair["cases"]["normal_continue"]["success"],
                    terminal_dz=float((heights(env) - z["base"]).max()),
                )
                record(stem, row, cmd, frames)
    finally:
        robot = env.robot
        env.close_env(clear_cache=True)
    return robot


def full(out, path, request, weights, robot):
    target = read(path)
    task, seed = target["task"], target["seed"]
    stem = out / path.stem
    if done(stem, weights):
        return robot
    env, chosen, prompt, metadata = fresh_scene(task, seed, robot, fixed=True)
    try:
        if seed != chosen or metadata["first_rgb"] != target["first_rgb"]:
            raise ValueError(
                f"Different initial observation {chosen} {metadata['first_rgb']} for {path}"
            )
        if prompt != target["instruction"]:
            print("Using archived wording", task, seed, repr(prompt), flush=True)
        row, cmd, frames = run(env, request, target["instruction"], weights)
        row.update(
            task=task,
            seed=seed,
            branch="full",
            first_rgb=metadata["first_rgb"],
            expert_success=True,
        )
        record(stem, row, cmd, frames)
    finally:
        robot = env.robot
        env.close_env(clear_cache=True)
    return robot


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/transfer"))
    p.add_argument("--base", type=Path, default=Path("runs/rt50"))
    p.add_argument("--tag", required=True)
    p.add_argument("--model", type=Path)
    p.add_argument("--split", choices=("dev", "test", "full", "start"), required=True)
    p.add_argument(
        "--tasks",
        nargs="+",
        default=[
            "grab_roller",
            "lift_pot",
            "shake_bottle",
            "pick_dual_bottles",
            "pick_diverse_bottles",
        ],
    )
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--only", nargs="+")
    a = p.parse_args()
    root, base = a.root.resolve(), a.base.resolve()
    out = root / "eval" / a.tag / a.split
    out.mkdir(parents=True, exist_ok=True)
    model = a.model.resolve() if a.model else base / read(base / "best.json")["path"]
    info = read(model / "policy.json")
    weights = info["weights_sha256"]
    if a.split == "full":
        paths = sorted((base / "eval/final/epoch-0057").glob("*.json"))
        if len(paths) != 50:
            raise ValueError("Incomplete reference")
        if a.only:
            paths = [p for p in paths if read(p)["task"] in a.only]
    else:
        paths = [
            s
            for t in a.tasks
            for s in branches(root, t, "test" if a.split == "start" else a.split)
        ]
        if a.only:
            paths = [p for p in paths if p.parent.name in a.only]
    init()
    robot = None
    paths = paths[a.shard :: a.world]
    if a.split == "full":
        paths = [p for p in paths if not done(out / p.stem, weights)]
        if not paths:
            return
    with worker(model) as request:
        for path in paths:
            print("Scene", path, flush=True)
            if a.split == "full":
                robot = full(out, path, request, weights, robot)
            else:
                robot = pairs(
                    root,
                    out,
                    path,
                    request,
                    weights,
                    a.split,
                    robot,
                    info.get("nominal"),
                )


if __name__ == "__main__":
    main()
