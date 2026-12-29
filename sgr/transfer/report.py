"""Audit paired rollouts, report only completed comparisons and provide safe playback identifiers."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np

from .select import choose, read
from .contact import teacher_of
from ..robotwin.scene import save


def validate(stem, weights):
    row = read(stem)
    if row["weights"] != weights:
        raise ValueError(f"Wrong policy at {stem}")
    commands = np.load(stem.with_suffix(".npy"), allow_pickle=False)
    n = row["steps"]
    if not (
        commands.shape == (n, 14)
        and np.isfinite(commands).all()
        and n <= row["limit"]
        and (row["success"] or n == row["limit"])
        and [e["step"] for e in row["events"]] == list(range(0, n, 8))
        and stem.with_suffix(".mp4").stat().st_size > 0
    ):
        raise ValueError(f"Incomplete rollout at {stem}")
    return row, commands


def display(row, cmd, clip):
    return dict(
        success=row["success"],
        steps=row["steps"],
        clip=clip,
        jaws=cmd[0, 6::7].tolist(),
        first_p=row["events"][0].get("retry_p"),
        retry=[e["step"] for e in row["events"] if e.get("retry")],
        reverified=[e["step"] for e in row["events"] if e.get("reverified")],
        end_dz=row.get("terminal_dz"),
    )


def summarize(data):
    return dict(
        n=len(data),
        before=sum(r["before"]["success"] for r in data),
        after=sum(r["after"]["success"] for r in data),
        gains=sum(r["after"]["success"] and not r["before"]["success"] for r in data),
        losses=sum(r["before"]["success"] and not r["after"]["success"] for r in data),
        triggered=sum(bool(r["after"]["retry"]) for r in data),
        first=sum(0 in r["after"]["retry"] for r in data),
        identical=sum(r["same_commands"] for r in data),
    )


def compare(root, pilot, selection, group):
    name = selection["name"]
    directory = root / "eval" / name / group
    results = []
    for path in sorted(directory.rglob("*.json")):
        new, cmd = validate(path, selection["weights"])
        task = new.get("task", "grab_roller")
        seed = new["seed"]
        branch = new.get("branch", "full")
        details = {}
        required = ["instruction", "seed", "limit"]
        new_clip = f"adapt-{name}-{group}-{path.stem}"
        if group == "language":
            reference = pilot / "language_probe/epoch-0057" / str(seed) / path.name
            old_clip = f"lang-epoch-0057-{seed}-{path.stem}"
            new_clip = f"adapt-{name}-language-{seed}-{path.stem}"
            required.extend(["initial", "source", "branch", "prompt_id"])
            details.update(source=new["source"], prompt_id=new["prompt_id"])
        elif group == "full":
            reference = pilot / "eval/final/epoch-0057" / path.name
            old_clip = f"final-epoch-0057-{path.stem}"
            required.extend(["first_rgb", "task", "expert_success"])
        elif group == "start":
            reference = root / "eval/base" / group / path.name
            if not reference.exists():
                continue
            old_clip = f"adapt-base-{group}-{path.stem}"
            required.extend(["first_rgb", "task", "control"])
        else:
            reference = root / "eval/base" / group / path.name
            old_clip = f"adapt-base-{group}-{path.stem}"
            required.extend(
                ["initial", "prefix", "control", "branch", "task", "source"]
            )
            physical = root / new["source"]
            if physical.parts[-4] != group:
                raise ValueError("Incorrect contact split")
            if physical.with_name("refined.json").exists():
                physical = physical.with_name("refined.json")
            pair = read(physical)
            if (
                not pair["paired"]
                or pair[branch] != new["initial"]
                or pair["normal"]["q"] != pair["miss"]["q"]
            ):
                raise ValueError(f"Changed observation {path}")
            teacher = teacher_of(pair)
            details.update(
                teacher=teacher,
                strict=bool(teacher and pair["cases"]["normal_continue"]["success"]),
                normal_control=pair["cases"]["normal_continue"]["success"],
                holdout=task == "pick_diverse_bottles",
            )
        old, prior = validate(reference, selection["base"])
        for key in required:
            if old[key] != new[key]:
                raise ValueError(f"Unmatched {key}: {path}")
        results.append(
            dict(
                task=task,
                seed=seed,
                branch=branch,
                prompt=new["instruction"],
                first_rgb=new.get("first_rgb") or new["initial"]["rgb"],
                before=display(old, prior, old_clip),
                after=display(new, cmd, new_clip),
                same_commands=np.array_equal(prior, cmd),
                **details,
            )
        )
    return results


def report(root, partial=False):
    selected = read(root / "selected.json")
    if choose(root) != selected:
        raise ValueError("Frozen selection changed")
    pilot = root.parent / "rt50"
    model = read(root / selected["path"] / "policy.json")
    if (
        hashlib.sha256(
            (root / selected["path"] / "policy.safetensors").read_bytes()
        ).hexdigest()
        != selected["weights"]
    ):
        raise ValueError("Modified checkpoint")
    training = model["adaptation"]
    groups = {}
    for group, expected in (
        ("dev", 16),
        ("test", 30),
        ("language", 36),
        ("full", 50),
        ("start", 15),
    ):
        records = compare(root, pilot, selected, group)
        if (not partial and len(records) != expected) or len(records) > expected:
            raise ValueError(f"Missing {group} comparisons: {len(records)}/{expected}")
        parts = {}
        for branch in ("normal", "miss", "full"):
            subset = [r for r in records if r["branch"] == branch]
            if not subset:
                continue
            parts[branch] = summarize(subset)
            if group == "language":
                for kind in ("recovery", "release"):
                    parts[f"{branch}_{kind}"] = summarize(
                        [r for r in subset if r["source"] == kind]
                    )
            if group in ("dev", "test"):
                for flag in ("teacher", "strict", "holdout"):
                    parts[f"{branch}_{flag}"] = summarize(
                        [r for r in subset if r[flag]]
                    )
                for task in sorted({r["task"] for r in subset}):
                    parts[f"{branch}_{task}"] = summarize(
                        [r for r in subset if r["task"] == task]
                    )
        groups[group] = dict(expected=expected, metrics=parts, records=records)
    # A new instruction must be absent from release and from all native training contact sources.
    cache = read(Path("cache/rt50/index.json"))
    exposed = set(" ".join(s.split()) for s in cache["sentences"])
    exposed.update(read(pilot / "diagnostic.json")["prompts"])
    tasks = Counter()
    for item in training["train_pairs"]:
        if item.startswith("pilot/"):
            tasks["grab_roller"] += 1
            continue
        if item.split("/")[1] != "train":
            raise ValueError("Split leakage")
        r = read(root / item)
        if not teacher_of(r) or r["task"] == training["holdout"]:
            raise ValueError(item)
        tasks[r["task"]] += 1
        exposed.add(" ".join(r["instruction"].split()))
    groups["test"]["text_overlap"] = sum(
        " ".join(r["prompt"].split()) in exposed for r in groups["test"]["records"]
    )
    diagnostics = {}
    for name in ("masked", "oracle"):
        folder = root / "eval/diagnostic" / name
        cases = [
            validate(p, selected["base"])[0] for p in sorted(folder.glob("*.json"))
        ]
        if len(cases) != 6:
            raise ValueError(name)
        diagnostics[name] = {
            b: sum(r["success"] for r in cases if r["branch"] == b)
            for b in ("normal", "miss")
        }
    trials = {}
    for name in (
        "bound",
        "swapped",
        "pilot",
        "early",
        "multi",
        "follow",
        "reach",
        "broad",
    ):
        stats = read(root / name / "best.json")
        trials[name] = dict(
            best=stats["epoch"],
            correct=stats["correct"],
            pairs=stats["pairs"],
            **read(root / name / "done.json"),
            memory=stats["memory"],
        )
    nominal = {}
    if (root / "nominal/scores.json").is_file():
        nominal = read(root / "nominal/scores.json")
        records = []
        for path in sorted((root / "eval/nominal/start").glob("*.json")):
            new, cmd = validate(path, selected["weights"])
            old, prior = validate(
                root / "eval" / selected["name"] / "start" / path.name,
                selected["weights"],
            )
            if new.get("nominal") != nominal["selected"] or any(
                new[k] != old[k]
                for k in (
                    "seed",
                    "task",
                    "instruction",
                    "first_rgb",
                    "control",
                    "limit",
                )
            ):
                raise ValueError(f"Changed nominal comparison {path}")
            records.append(
                dict(
                    task=old["task"],
                    seed=old["seed"],
                    branch="full",
                    prompt=old["instruction"],
                    before=display(
                        old, prior, f"adapt-{selected['name']}-start-{path.stem}"
                    ),
                    after=display(new, cmd, f"adapt-nominal-start-{path.stem}"),
                    same_commands=np.array_equal(cmd, prior),
                )
            )
        if records:
            if not partial and len(records) != 15:
                raise ValueError("Incomplete nominal controls")
            groups["noise"] = dict(
                expected=15, metrics=dict(full=summarize(records)), records=records
            )
    reproduction = None
    if (root / "replicate/done.json").is_file():
        trained = root / "replicate"
        path = trained / read(trained / "best.json")["path"]
        reproduction = hashlib.sha256(
            (path / "policy.safetensors").read_bytes()
        ).hexdigest()
        if reproduction != selected["weights"]:
            raise ValueError("Reproduction mismatch")
    return dict(
        **selected,
        nominal=nominal,
        reproduction=reproduction,
        training=training,
        tasks=dict(tasks),
        parameters=model["parameters"],
        diagnostics=diagnostics,
        groups=groups,
        experiments=trials,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/transfer"))
    p.add_argument("--out", type=Path, default=Path("results/transfer.json"))
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    result = report(a.root, a.partial)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    save(a.out, result)
    for name, g in result["groups"].items():
        print(
            name,
            len(g["records"]),
            {k: v for k, v in g["metrics"].items() if "_" not in k},
        )
