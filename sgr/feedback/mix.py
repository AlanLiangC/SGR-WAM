"""Assemble checked, on-contact training pairs, retaining the previous independent split."""

import argparse
import time
from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from ..large.train import digest, write
from ..large.vision import load_encoder
from .data import Data, fold, outcomes, validate, verified
from .language import pooled
from .scenes import CONFIG, cohort, location, read


def subset(family, rank):
    if family == "expert":
        return rank < 152
    if family == "offset":
        return rank < 76
    if family == "shallow":
        return rank < 38
    raise ValueError("Unexpected training branch")


def compile_trials(root, out, families, wait_seconds=0):
    import numpy as np

    data = Data(load_encoder("cuda"), crossed=True)
    sources, stats = {}, {}
    for branch in families:
        count = Counter()
        for i, job in enumerate(cohort("train")):
            if not subset(branch, i):
                break
            key = job["task"] + "/" + str(job["start"])
            parent = root / "harvest" / branch / key
            meta = parent / "control.json"
            scene = read(location(root, job) / "scene.json")
            if wait_seconds and not meta.is_file():
                print("Awaiting render", branch, key, flush=True)
                due = time.monotonic() + wait_seconds
                while not meta.is_file() and time.monotonic() < due:
                    time.sleep(1)
            row = read(meta)
            validate(row, job, scene)
            intervention = {"expert": "lead", "offset": "bias", "shallow": "shallow"}[
                branch
            ]
            if (
                not row["crossed"]
                or not row.get(intervention)
                or row.get("pulse") is not None
            ):
                raise ValueError(f"Physical intervention mismatch at {meta}")
            sources[branch + "/" + key] = digest(meta)
            count["episodes"] += 1
            count["normal_success"] += bool(row.get("native"))
            count["measured"] += row.get("miss_continue") is not None
            count["interrupted_failed"] += row.get("miss_continue") is False
            count["matched"] += not bool(row.get("rejection"))
            for t in row.get("attempts", []):
                if "intact" in t:
                    y = outcomes(t)
                    count["crossed"] += 1
                    count["opposite"] += int(
                        y[0, 0] and not y[0, 1] and not y[1, 0] and y[1, 1]
                    )
                if verified(t):
                    count[fold(job["start"]) + "_recoveries"] += 1
            if row.get("archive") and (branch == "expert" or not row.get("rejection")):
                if digest(parent / "data.npz") != row["archive"]:
                    raise ValueError("Mismatched simulation record")
                with np.load(parent / "data.npz") as f:
                    data.expert(job, row, f, include_clean=branch == "expert")
        stats[branch] = dict(count)
        print(branch, stats[branch], flush=True)
    data.export(out, {"config": digest(CONFIG), "sources": sources, "physical": stats})


def checked(path):
    meta = read(path.with_suffix(".json"))
    if digest(path) != meta["sha256"]:
        raise ValueError("Changed feature cache")
    return meta, load_file(path)


def join(out, raw, root, legacy, prior_root):
    from .foundation import Text

    encoder = Text()
    tasks = read(CONFIG)["recovery_tasks"]
    features = []
    inputs = {}
    values = {}
    prompts = {}
    banks = [(raw, root)]
    if legacy is not None:
        banks.insert(0, (legacy, prior_root))
    for bank, base in banks:
        info, tensors = checked(bank)
        if not set(info["tasks"]) <= set(tasks):
            raise ValueError("Recovery task overlap")
        target_config = CONFIG if bank == raw else CONFIG.with_name("feedback.json")
        if digest(target_config) != info["config"]:
            raise ValueError("Changed dataset protocol")
        remap = torch.tensor([tasks.index(k) for k in info["tasks"]], dtype=torch.long)
        inc = sum(len(v) for v in features)
        features.append(tensors.pop("latents"))
        inputs[bank.name] = info["sha256"]
        for name, n in info["train_examples"].items():
            if not n or name.endswith("/tracks"):
                continue
            split = name.split("/")[0]
            group = {
                s.rsplit("/", 1)[-1]: v
                for s, v in tensors.items()
                if s.startswith(name + "/")
            }
            group["task"] = remap[group["task"]]
            for key in ("z", "target", "intact"):
                if key in group:
                    group[key] = group[key] + inc
            langs = []
            for j, start in zip(
                group["task"].tolist(), group["start"].tolist(), strict=True
            ):
                task = tasks[j]
                if split != fold(start):
                    raise ValueError("Calibration contamination")
                key = (task, start)
                if key not in prompts:
                    row = read(base / "scenes/train" / task / str(start) / "scene.json")
                    if (
                        row["transfer"]
                        or row["task"] != task
                        or row["split"] != "train"
                        or row["start"] != start
                    ):
                        raise ValueError("Prompt provenance mismatch")
                    prompts[key] = pooled(encoder(row["instruction"])).to(
                        torch.bfloat16
                    )
                langs.append(prompts[key])
            group["language"] = torch.stack(langs)
            for k, v in group.items():
                values.setdefault(name + "/" + k, []).append(v)
    tensors = {k: torch.cat(v) for k, v in values.items()}
    tensors["latents"] = torch.cat(features)
    sizes = {}
    counts = {}
    for key, v in tensors.items():
        if key == "latents":
            continue
        name, field = key.rsplit("/", 1)
        if sizes.setdefault(name, len(v)) != len(v):
            raise ValueError("Incomplete feature set")
        if field == "task":
            counts[name] = dict(Counter(tasks[j] for j in v.tolist()))
        if field in ("intact", "z", "target") and (
            v.min() < 0 or v.max() >= len(tensors["latents"])
        ):
            raise ValueError("Invalid frame reference")
    tmp = out.with_suffix(".part")
    save_file(tensors, tmp)
    tmp.replace(out)
    row = {
        "config": digest(CONFIG),
        "inputs": inputs,
        "train_examples": sizes,
        "counts": counts,
        "physical": info["physical"],
        "tasks": tasks,
        "sha256": digest(out),
        "prompts": len(prompts),
    }
    write(out.with_suffix(".json"), row)
    print("Merged", sizes, "from", len(prompts), "distinct starts", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/generalization"))
    p.add_argument("--cache", type=Path, default=Path("cache/generalization"))
    p.add_argument(
        "--legacy", type=Path, default=Path("cache/feedback/replay.safetensors")
    )
    p.add_argument("--prior-root", type=Path, default=Path("runs/feedback"))
    p.add_argument(
        "--physical-only", action="store_true", help="Exclude all legacy pulse samples"
    )
    p.add_argument(
        "--wait-seconds",
        type=int,
        default=0,
        help="Allow concurrent simulation and encoding",
    )
    args = p.parse_args()
    if CONFIG.stem != "generalization":
        p.error("Set SGR_FEEDBACK_STUDY=generalization")
    args.cache.mkdir(parents=True, exist_ok=True)
    raw, out = (args.cache / (key + ".safetensors") for key in ("physical", "mixed"))
    if args.physical_only:
        out = args.cache / "natural.safetensors"
        args.legacy = None
    if out.exists():
        raise FileExistsError(out)
    if not raw.exists():
        compile_trials(
            args.root, raw, ["expert", "offset", "shallow"], args.wait_seconds
        )
    torch.cuda.empty_cache()
    join(out, raw, args.root, args.legacy, args.prior_root)


if __name__ == "__main__":
    main()
