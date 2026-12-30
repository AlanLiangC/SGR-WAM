"""Disentangle prediction errors, commanded motion and physical joint tracking."""

import argparse
import csv
from pathlib import Path

import numpy as np

from ..feedback import manifest_hash
from ..feedback.branch import cohort
from ..feedback.centering import active, center, difference
from ..feedback.field import load_anchor, reference
from ..robotwin.scene import save
from .evaluate import read, sha
from .field_report import check_episode
from .outcomes import Hands, check, errors, references, summary
from .report import paired


def statistics(values):
    v = np.asarray(values)
    return {
        "n": len(v),
        "median": round(float(np.median(v)), 6),
        "median_abs": round(float(np.median(abs(v))), 6),
        "p90_abs": round(float(np.quantile(abs(v), 0.9)), 6),
    }


def reliability():
    """Check persistence near contact using only the 100 calibration episodes."""
    src = Path("runs/generation")
    by_arm = [[], []]
    for path in sorted((src / "eval/release").glob("*.json")):
        r = read(path)
        if r["start"] not in (1280000, 1280100):
            raise ValueError("Calibration leakage")
        a = np.load(path.with_suffix(".npy"))
        d = np.load(
            src / "scenes/generation" / r["task"] / str(r["start"]) / "plan.npy"
        )
        for i, use in enumerate(active(a[:24])):
            if use:
                by_arm[i].append(difference(a[47, i * 7], d[47, i * 7]))
    ratios = []
    for x in by_arm:
        m = np.median(x)
        scale = 1.4826 * np.median(np.abs(np.asarray(x) - m))
        ratios.append(float(abs(m) / max(scale, 1.0e-5)))
    return ratios


def lock(root):
    """Compare the same two policies under a filter decided before the first action."""
    ratios = reliability()
    cfg = {
        "ratios": ratios,
        "min_ratio": 2.0,
        "max_support": 10.0,
        "center": manifest_hash(read(root / "center.json")),
    }
    records = {}
    for test in (False, True):
        source = Path("runs/field" if test else "runs/branch")
        for path in sorted((source / "scenes/branch").glob("*/*/scene.json")):
            scene = read(path)
            stem = f"{scene['task']}-{scene['start']}"
            # The saved first FastWAM proposal is identical for both t=24 routes.
            tag = "release" if test else "rank"
            u = np.load(source / "eval" / tag / (stem + ".npy"))[:24]
            a, _ = load_anchor(Path("runs/field"), stem, not test)
            if a["rgb"] != scene["rgb"]:
                raise ValueError("Wrong initial observation")
            reliable = bool(
                (active(u) & (np.asarray(ratios) >= cfg["min_ratio"])).any()
            )
            records[stem] = {
                "reliable": reliable,
                "apply": reliable and a["support"] <= cfg["max_support"],
                "proposal": sha(u),
                "support": a["support"],
                "anchor": a["proposal"],
            }
    if len(records) != 400:
        raise ValueError("Expected both cohorts")
    data = {"config": cfg, "records": records}
    dest = root / "gate.json"
    if dest.exists() and read(dest) != data:
        raise ValueError("Refusing to change previously locked choices")
    save(dest, data)
    print("Frozen", cfg, manifest_hash(data))


def closure(u, j):
    at = np.flatnonzero(u[:, 7 * j + 6] < 0.45)
    if len(at) and 32 <= at[0] <= 104:
        return int(at[0])
    return None


def diagnostics(field, hands):
    servo = sorted((field / "servo").glob("*.npz"))
    if len(servo) != 50 or any(not p.stem.endswith("-1290000") for p in servo):
        raise ValueError("Missing servo measurement")
    checks = {}
    with np.load(field / "residuals.npz") as data:
        if any(i % 20 == 19 for i in data["ids"]) or len(np.unique(data["ids"])) != 300:
            raise ValueError("Expected 300 training trajectories")
        for j, arm in enumerate(("left", "right")):
            yaw = j * 7
            g = yaw + 6
            align = []
            for path in servo:
                with np.load(path) as s:
                    k = closure(s["sent"], j)
                    if k is not None:
                        align.append(
                            [
                                s["sent"][k, yaw] - s[name][k, yaw]
                                for name in ("targets", "actual")
                            ]
                        )
            good = (data["valid"] == 24) & (data["t"] == 48)
            x = data["ref"][good]
            y = data["pred"][good]
            crosses = (x[:, 0, g] > 0.65) & (x[:, -1, g] < 0.65)
            teacher = difference(y[crosses, -1, yaw], x[crosses, -1, yaw])
            checks[arm] = {
                "target": statistics(np.array(align)[:, 0]),
                "actual": statistics(np.array(align)[:, 1]),
                "train_t72": statistics(teacher),
            }
    old = [[], []]
    for d in read(field / "development.json"):
        key = d["stem"]
        a = read(field / "dev_anchor" / (key + ".json"))
        scene = Path(a["scene"])
        if int(scene.name) < 1280000:
            continue
        v = np.load(scene / "plan.npy")
        u = np.load(Path(d["ref"]).with_suffix(".npy"))
        for j in range(2):
            i, k = closure(u, j), closure(v, j)
            if i is None or k is None:
                continue
            if np.linalg.norm(hands(u[i])[j] - hands(v[k])[j]) <= 0.05:
                old[j].append(difference(u[i, 7 * j], v[k, 7 * j]))
    for arm, x in zip(checks.values(), old, strict=True):
        arm["paired_development"] = statistics(x)
    return checks


def compare(root, source, test, hands):
    tasks = read(Path("cache/rt50/index.json"))["tasks"]
    model = read(root / "center.json")
    decisions = read(root / "gate.json")
    if decisions["config"]["center"] != manifest_hash(model):
        raise ValueError("Different calibration parameters")
    jobs = sorted(
        cohort(tasks, 1300000 if test else 1290000),
        key=lambda j: (j["task"], j["start"]),
    )
    entries = []
    for job in jobs:
        task, start = job["task"], job["start"]
        key = f"{task}-{start}"
        path = source / "scenes/branch" / task / str(start) / "scene.json"
        scene, demo, target = references(path, hands)
        if any(scene[k] != val for k, val in job.items()):
            raise ValueError("Changed cohort")
        trial, u = check(root, scene, "center", handoff=0)
        check_episode(trial, u, scene, "center")
        orig = source / "eval/release" / (key + ".json") if test else reference(key)
        ref = read(orig)
        raw = np.load(orig.with_suffix(".npy"))
        check_episode(ref, raw, scene, ref["tag"])
        with np.load(root / "eval/center" / (key + ".npz")) as state:
            first = state["first"]
        corrected = center(first, np.array(model["bias"], np.float32))
        choice = decisions["records"][key]
        if sha(first) != choice["proposal"]:
            raise ValueError("Changed initial proposal")
        if (
            trial["interventions"]
            or trial["signature"] != manifest_hash(model)
            or not np.array_equal(first, raw[:24])
            or not np.array_equal(u[:24], corrected)
        ):
            raise ValueError("Calibration or first proposal changed")
        entries.append(
            dict(
                task=task,
                start=start,
                seed=scene["seed"],
                rgb=scene["rgb"],
                release=int(ref["success"]),
                reliable=int(choice["reliable"]),
                apply=int(choice["apply"]),
                support=round(choice["support"], 5),
                center=int(trial["success"]),
                release_steps=len(raw),
                center_steps=len(u),
                raw=sha(raw),
                commands=sha(u),
                **{
                    tag + "_" + k: v
                    for tag, x in [("center", u), ("release", raw)]
                    for k, v in errors(hands, x, demo, target).items()
                },
            )
        )
    pulse = [
        frozenset(d["rgb"] for d in entries[i : i + 4])
        for i in range(0, len(entries), 4)
    ]
    hit = {
        k: np.array([r[k] for r in entries], bool).reshape(-1, 4)
        for k in ["release", "center"]
    }
    measures = {
        k: dict(
            **summary(
                [
                    {
                        name: d[k + "_" + name]
                        for name in ("hand24_cm", "hand_cm", "joint_mae")
                    }
                    for d in entries
                ]
            ),
            success=int(hit[k].sum()),
        )
        for k in hit
    }
    tests = {}
    for name in ("reliable", "apply"):
        mask = np.array([d[name] for d in entries], bool).reshape(-1, 4)
        selected = np.where(mask, hit["center"], hit["release"])
        tests[name] = dict(
            eligible=int(mask.sum()),
            success=int(selected.sum()),
            **paired(selected, hit["release"], pulse),
        )
    return {
        "metrics": measures,
        "paired": paired(hit["center"], hit["release"], pulse),
        "gates": tests,
    }, entries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/centering"))
    p.add_argument("--test", action="store_true")
    p.add_argument("--lock", action="store_true")
    args = p.parse_args()
    if args.lock:
        return lock(args.root)
    hands = Hands()
    gate = read(args.root / "gate.json")
    data = {
        "format": "sgr-centering-1",
        "model": read(args.root / "center.json"),
        "gate": gate["config"],
        "signature": manifest_hash(gate),
        "diagnostics": diagnostics(Path("runs/field"), hands),
    }
    data["development"], entries = compare(args.root, Path("runs/branch"), False, hands)
    if args.test:
        data["test"], more = compare(args.root, Path("runs/field"), True, hands)
        entries.extend(more)
    save(args.root / "report.json", data)
    with (args.root / "episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(entries[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(entries)
    print(data["diagnostics"], data["development"], data.get("test"))


if __name__ == "__main__":
    main()
