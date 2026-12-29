"""Audit complete rollouts, lock models on dev, and export paired evidence for the console."""

import argparse
import csv
import hashlib
import json
import re
import time
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np

from . import RELEASE, manifest_hash
from .evidence import (
    check_events,
    check_intervention,
    disrupted,
    intervention_summary,
    timing,
)
from .scenes import CONFIG, cohort, location, read

PLAN = CONFIG.with_name(CONFIG.stem + "_eval.json")
SPECS = read(PLAN)
LABELS = dict(SPECS["labels"])
# These development diagnostics are not candidates in either locked selection.
if CONFIG.stem == "generalization":
    LABELS.update(vision="消融 · 去掉语言查询", natural="消融 · 只用碰撞开启的分支")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    tmp.replace(path)


def export_table(path, dashboard, selection, groups):
    """One row per held-out opening and condition. Keep repeated views explicit."""
    records = []
    for key in ("clean-normal", "test-normal", "test-delay"):
        pairs = read(dashboard / selection / f"{key}.json")
        lookups = {}
        for arm in ("original", "regulated", "steady"):
            meta = groups.get(arm, {}).get("metrics", {}).get(key)
            if meta and meta["all"]["n"] == meta["expected"]:
                lookups[arm] = {
                    (row["task"], row["start"]): row["b"]
                    for row in read(dashboard / arm / f"{key}.json")
                }
        for row in pairs:
            task, start = row["task"], row["start"]
            scene = read(
                dashboard.parent
                / "scenes"
                / key.split("-")[0]
                / task
                / str(start)
                / "scene.json"
            )
            a, b = row["a"], row["b"]
            prior = lookups.get("original", {}).get((task, start))
            full = lookups.get("regulated", {}).get((task, start))
            motion = lookups.get("steady", {}).get((task, start))
            records.append(
                {
                    "group": key,
                    "task": task,
                    "start": start,
                    "seed": row["seed"],
                    "held_out_recovery": int(row["transfer"]),
                    "fastwam": int(a["success"]),
                    "v3": int(prior["success"]) if prior else "",
                    "selected": selection,
                    "v5": int(b["success"]),
                    "net": int(b["success"]) - int(a["success"]),
                    "regulated": int(full["success"]) if full else "",
                    "steady": int(motion["success"]) if motion else "",
                    "baseline_steps": a["steps"],
                    "steps": b["steps"],
                    "resets": " ".join(map(str, b["resets"])),
                    "fault_begin": b["fault"][0],
                    "fault_end": b["fault"][1],
                    "prefix": row["prefix"],
                    "prefix_equal": int(row["prefix_equal"]),
                    "first_frame": scene["rgb"],
                    "instruction": row["prompt"],
                    "replay": f"http://127.0.0.1:7860/sgr?compare={selection}&group={key}&scene={task}-{row['seed']}#feedback",
                }
            )
    tmp = path.with_suffix(".part")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        output = csv.DictWriter(f, fieldnames=list(records[0]))
        output.writeheader()
        output.writerows(records)
    tmp.replace(path)


def register(root, tag, relative):
    if tag not in LABELS or tag in {"release", "phase"}:
        raise ValueError("Unknown study arm")
    folder = (root / relative).resolve()
    key = folder.relative_to(root.resolve()).as_posix()
    if not re.fullmatch(r"[a-z0-9_-]+/[a-z0-9_-]+", key):
        raise ValueError("Expected RUN/EPOCH within experiment directory")
    path = folder / "policy.json"
    meta = read(path)
    if (
        meta.get("format")
        not in ("sgr-feedback-v3", "sgr-feedback-v4", "sgr-feedback-v5")
        or meta["release"] != RELEASE
        or digest(folder / "policy.safetensors") != meta["weights_sha256"]
    ):
        raise ValueError("Mismatched base or adapter")
    pointer = {
        "path": key,
        "tag": tag,
        "weights": meta["weights_sha256"],
        "manifest": digest(path),
        "signature": manifest_hash(meta),
        "format": meta["format"],
    }
    output = root / "registry" / f"{tag}.json"
    if output.exists() and read(output) != pointer:
        raise ValueError("This evaluation tag already belongs to a different model")
    save(output, pointer)
    return pointer


def registered(root):
    arms = {"release": {"tag": "release", "weights": RELEASE, "signature": RELEASE}}
    for f in sorted((root / "registry").glob("*.json")):
        p = read(f)
        model = root / p["path"]
        if (
            f.stem != p["tag"]
            or f.stem not in LABELS
            or not model.resolve().is_relative_to(root.resolve())
            or digest(model / "policy.json") != p["manifest"]
            or digest(model / "policy.safetensors") != p["weights"]
        ):
            raise ValueError(f"Registration mismatch: {f}")
        arms[f.stem] = p
    return arms


def sign_test(wins, losses):
    n = wins + losses
    return min(1, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)


def stats(rows):
    n = len(rows)
    left = sum(r["a"]["success"] for r in rows)
    right = sum(r["b"]["success"] for r in rows)
    wins = sum(r["b"]["success"] and not r["a"]["success"] for r in rows)
    losses = wins + left - right
    fired = sum(bool(r["b"]["resets"]) for r in rows)
    resets = sum(len(r["b"]["resets"]) for r in rows)
    active = [r for r in rows if r["b"]["resets"]]
    both_success = [r for r in rows if r["a"]["success"] and r["b"]["success"]]
    steps = [
        r["b"]["steps"] - r["a"]["steps"]
        for r in both_success
        if "steps" in r["a"] and "steps" in r["b"]
    ]
    improved = sum(
        r["b"]["success"] and not r["a"]["success"] and bool(r["b"]["resets"])
        for r in rows
    )
    groups = sorted({r["task"] for r in rows})
    counts = {}
    for task in groups:
        group = [r for r in rows if r["task"] == task]
        counts[task] = [
            sum(r[side]["success"] for r in group) for side in ["a", "b"]
        ] + [len(group)]
    # Resample whole tasks. Intervals are descriptive, especially on just six transfer tasks.
    ci = None
    if len(groups) >= 2:
        c = np.array(list(counts.values()))
        sample = np.random.default_rng(420).integers(0, len(c), (10000, len(c)))
        a, b, m = c[sample].sum(1).T
        ci = np.quantile(100 * (b - a) / m, [0.025, 0.975]).round(2).tolist()
    return {
        "n": n,
        "a": left,
        "b": right,
        "gain": right - left,
        "wins": wins,
        "losses": losses,
        "both": right - wins,
        "neither": n - left - wins,
        "affected": fired,
        "fired_on_base_success": sum(r["a"]["success"] for r in active),
        "fired_on_base_failure": sum(not r["a"]["success"] for r in active),
        "resets": resets,
        "successful_pairs": {
            "n": len(steps),
            "faster": sum(s < 0 for s in steps),
            "slower": sum(s > 0 for s in steps),
            "step_delta": sum(steps),
            "mean_delta": round(float(np.mean(steps)), 3) if steps else None,
        },
        "wins_with_reset": improved,
        "resets_by_episode": intervention_summary(rows),
        "prefix_equal": sum(r["prefix_equal"] for r in rows),
        "delayed_win": sum(
            r["b"]["success"]
            and not r["a"]["success"]
            and bool(r["b"]["resets"])
            and r["b"]["fault"][-1] is not None
            and r["b"]["resets"][0] >= r["b"]["fault"][-1]
            for r in rows
        ),
        "interventions_applied": sum(r["b"]["fault"][0] is not None for r in rows),
        "p": sign_test(wins, losses),
        "task_bootstrap_pp": ci,
        "tasks": counts,
    }


def grade(pairs):
    """Require retention first, then maximize aggregate success. Fewer resets break ties."""
    normal = pairs["dev-normal"]["all"]
    passed = normal["gain"] >= SPECS["protocol"]["minimum_preservation"]
    if "dev-pulse" not in pairs:
        return [int(passed), normal["b"], -normal["losses"], -normal["resets"]]
    pulse = pairs["dev-pulse"]["all"]
    return [
        int(passed),
        normal["b"] + pulse["b"],
        normal["b"],
        -normal["resets"] - pulse["resets"],
    ]


def brief(row, clip):
    resets = [e["step"] for e in row["events"] if e.get("buffer_reset")]
    risk = [
        [
            e["step"],
            round(e["retry_p"], 4),
            round(e["gate"], 4),
            round(e["forecast"], 4),
            e.get("continue_risk"),
            e.get("correction_risk"),
            e.get("stalled", False),
        ]
        for e in row["events"]
        if e.get("verified")
    ]
    latencies = [e["latency_ms"] for e in row["events"] if e["step"] > 0]
    return {
        "success": row["success"],
        "steps": row["steps"],
        "clip": clip,
        "resets": resets,
        "risk": risk,
        "fault": row.get("delay") or row.get("pulse") or [None, None],
        "median_ms": round(float(np.median(latencies)), 2) if latencies else None,
    }


class Study:
    def __init__(self, root):
        self.root = root
        self.arms = registered(root)
        self.episode = lru_cache(maxsize=3000)(self._episode)

    def _episode(self, tag, branch, split, task, start):
        path = self.root / "eval" / tag / split / branch / f"{task}-{start}.json"
        if not path.exists():
            return None
        row = read(path)
        cfg = self.arms[tag]
        if (
            row["weights"] != cfg["weights"]
            or row.get("signature", RELEASE) != cfg["signature"]
            or row["tag"] != tag
            or row["branch"] != branch
            or row["steps"] > row["limit"]
            or not row["expert_success"]
            or not isinstance(row["success"], bool)
        ):
            raise ValueError(f"Changed run manifest {path}")
        actions = np.load(path.with_suffix(".npy"))
        if (
            not np.isfinite(actions).all()
            or actions.shape != (row["steps"], 14)
            or hashlib.sha256(actions.tobytes()).hexdigest() != row["commands"]
            or [e["step"] for e in row["events"]] != list(range(0, len(actions), 8))
        ):
            raise ValueError(f"Damaged commands {path}")
        if not path.with_suffix(".npz").exists():
            raise FileNotFoundError(path.with_suffix(".npz"))
        check_events(row)
        with np.load(path.with_suffix(".npz")) as recorded:
            requested = check_intervention(row, actions, recorded)
        if split != "train" and not path.with_suffix(".mp4").exists():
            raise FileNotFoundError(path.with_suffix(".mp4"))
        return row, actions, requested

    def compare(self, tag, split, branch, base="release", *, require=False, count=None):
        rows = []
        events = {"a": [], "b": []}
        distinct = {}
        jobs = list(cohort(split))[:count]
        for job in jobs:
            task, start = job["task"], job["start"]
            pair = [self.episode(x, branch, split, task, start) for x in [base, tag]]
            if None in pair:
                if require:
                    raise ValueError(
                        f"Missing paired run {tag}/{split}/{branch}/{task}-{start}"
                    )
                continue
            (a, x, rx), (b, y, ry) = pair
            scene = read(location(self.root, job) / "scene.json")
            fields = [*job, "initial", "rgb", "seed", "instruction", "limit"]
            if any(a[k] != scene[k] or b[k] != scene[k] for k in fields):
                raise ValueError(f"Unmatched start {tag}/{task}-{start}")
            row = {
                "task": task,
                "start": start,
                "seed": a["seed"],
                "prompt": a["instruction"],
                "transfer": a["transfer"],
            }
            for side, sample in [("a", a), ("b", b)]:
                events[side].extend(sample["events"])
                prefix = "goal" if CONFIG.stem == "generalization" else "contact"
                clip = (
                    f"{prefix}-{sample['tag']}--{split}-{branch}-{task}-{start}"
                    if split != "train"
                    else None
                )
                row[side] = brief(sample, clip)
            end = min([len(x), len(y)] + row["a"]["resets"] + row["b"]["resets"])
            row.update(
                prefix_equal=np.array_equal(x[:end], y[:end])
                and np.array_equal(rx[:end], ry[:end])
                and (
                    len(x) == len(y) or bool(row["a"]["resets"] or row["b"]["resets"])
                ),
                prefix=end,
            )
            distinct.setdefault(scene["rgb"], row)
            rows.append(row)
        summary = {"expected": len(jobs), "all": stats(rows)}
        summary["timing"] = {k: timing(v) for k, v in events.items()}
        if len(distinct) < len(rows):
            summary["first_per_rgb"] = stats(list(distinct.values()))
        if split == "test" or (split == "clean" and CONFIG.stem == "generalization"):
            for label, flag in [("trained", False), ("transfer", True)]:
                summary[label] = stats([r for r in rows if r["transfer"] == flag])
        return summary, rows

    def select(self, version):
        tags = SPECS[version]
        scores = {}
        prior = self.prior() if version == "v5" else "release"
        for tag in tags:
            if (
                tag not in self.arms
                or version != "prior"
                and self.arms[tag].get("format") != f"sgr-feedback-{version}"
            ):
                raise ValueError(f"Missing {tag}")
            if version == "v5":
                policy = read(self.root / self.arms[tag]["path"] / "policy.json")
                if policy.get("sampling", {}) != self.sampling(prior):
                    raise ValueError("Changed nominal policy after selection")
            result = {
                f"dev-{b}": self.compare(tag, "dev", b, require=True)[0]
                for b in SPECS["protocol"]["development"]["dev"]
            }
            scores[tag] = grade(result)
        winner = max(tags, key=scores.get)
        pointer = dict(
            self.arms[winner],
            scores=scores,
            plan=digest(PLAN),
            config=digest(CONFIG),
            accepted=bool(scores[winner][0]),
        )
        dest = self.root / f"selected-{version}.json"
        if dest.exists():
            old = read(dest)
            if old != dict(pointer, locked_at=old["locked_at"]):
                raise ValueError("The development choice was already locked")
        else:
            if any(
                list((self.root / "eval" / k / s).glob("*/*.json"))
                for k in tags
                if k != "release"
                for s in ("test", "clean")
            ):
                raise RuntimeError("Cannot lock a candidate after evaluation")
            save(dest, dict(pointer, locked_at=time.time()))
        print("Locked", version, winner, scores)

    def sampling(self, tag):
        if tag == "release":
            return {}
        model = read(self.root / self.arms[tag]["path"] / "policy.json")
        if model.get("verification") != "off":
            raise ValueError("Expected nominal-only control")
        return model["sampling"]

    def prior(self):
        pointer = read(self.root / "selected-prior.json")
        tag = pointer["tag"]
        if (
            pointer["plan"] != digest(PLAN)
            or pointer["config"] != digest(CONFIG)
            or tag not in SPECS["prior"]
            or any(pointer[k] != v for k, v in self.arms[tag].items())
        ):
            raise ValueError("Invalid prior selection")
        return tag

    def publish(self, final=()):
        summary = {}
        for version in ("v3", "v4", "v5"):
            if version not in SPECS:
                continue
            f = self.root / f"selected-{version}.json"
            if not f.is_file():
                continue
            p = read(f)
            if (
                p["config"] != digest(CONFIG)
                or p["plan"] != digest(PLAN)
                or any(p[k] != v for k, v in self.arms[p["tag"]].items())
            ):
                raise ValueError(f"Stale selection {f}")
            summary[version] = {
                k: p[k] for k in ("tag", "scores", "accepted", "weights", "locked_at")
            }
        required = [summary[v]["tag"] for v in final]
        if "v4" in final and "ungated" not in self.arms:
            raise ValueError("Missing the recovery-off control for V4")
        comparisons = {}
        for tag in self.arms:
            if tag == "release":
                continue
            comparisons[tag] = "release"
        if "v4" in summary and "ungated" in self.arms:
            comparisons["guard"] = "ungated"
        if "v5" in summary:
            prior = self.prior()
            summary["v5"]["prior"] = prior
            if "steady" in self.arms and "regulated" in self.arms:
                comparisons["trigger"] = "steady"
            if "original" in self.arms:
                comparisons["upgrade"] = "original"
            if prior != "release":
                comparisons["effect"] = prior
                if "v5" in final:
                    required.extend([prior, "effect"])
        groups = {}
        for name, base in comparisons.items():
            tag = summary["v4"]["tag"] if name == "guard" else name
            if name in ("effect", "upgrade"):
                tag = summary["v5"]["tag"]
            if name == "trigger":
                tag = "regulated"
            for split, branches in {
                **SPECS["protocol"]["development"],
                **SPECS["protocol"]["evaluation"],
            }.items():
                if name in ("original", "upgrade") and split != "clean":
                    continue
                if name in ("vision", "natural") and split != "dev":
                    continue
                normals = []
                for branch in branches:
                    data, rows = self.compare(
                        tag,
                        split,
                        branch,
                        base,
                        require=name in required
                        or ("v5" in final and name in ("original", "upgrade"))
                        or ("v4" in final and name == "guard" and split != "dev"),
                    )
                    if not rows:
                        continue
                    if branch == "normal":
                        normals = rows
                    else:
                        data["disrupted"] = disrupted(rows, normals)
                    key = f"{split}-{branch}"
                    group = groups.setdefault(
                        name,
                        {
                            "label": LABELS[tag],
                            "tag": tag,
                            "base": base,
                            "reference": LABELS[base],
                            "study": CONFIG.stem,
                            "nominal_only": tag in SPECS.get("prior", []),
                            "metrics": {},
                        },
                    )
                    group["metrics"][key] = data
                    save(self.root / "dashboard" / name / (key + ".json"), rows)
        report = {
            "version": 1,
            "protocol": {
                "config": digest(CONFIG),
                "plan": digest(PLAN),
                "base_sha256": RELEASE,
            },
            "selected": summary,
            "comparisons": groups,
            "updated": time.time(),
        }
        save(self.root / "dashboard/index.json", report)
        if final:
            if "v5" in final:
                for name in ("motion", "audit", "calibration", "selected-prior"):
                    if (self.root / (name + ".json")).exists():
                        report[name] = read(self.root / (name + ".json"))
                report["training"] = {}
                for k in ("goal", "natural", "vision"):
                    path = self.root / k
                    if (path / "completed.json").is_file():
                        report["training"][k] = {
                            "settings": read(path / "settings.json"),
                            "final": read(path / "completed.json"),
                            "validation": [
                                json.loads(line)
                                for line in (path / "validation.jsonl")
                                .read_text()
                                .splitlines()
                            ],
                        }
                export_table(
                    self.root / "episodes.csv",
                    self.root / "dashboard",
                    summary["v5"]["tag"],
                    groups,
                )
            save(self.root / "report.json", report)
            if self.root.resolve() == Path("runs", CONFIG.stem).resolve():
                save(Path("results", CONFIG.stem + ".json"), report)
                if "v5" in final:
                    Path("results/generalization.csv").write_bytes(
                        (self.root / "episodes.csv").read_bytes()
                    )
        print(
            "Published",
            list(groups),
            "locked",
            {k: v["tag"] for k, v in summary.items()},
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs", CONFIG.stem))
    p.add_argument(
        "--register",
        nargs=2,
        metavar=("NAME", "RUN/EPOCH"),
        action="append",
        default=[],
    )
    p.add_argument(
        "--lock", choices=tuple(k for k in ("prior", "v3", "v4", "v5") if k in SPECS)
    )
    p.add_argument(
        "--final",
        nargs="+",
        choices=tuple(k for k in ("v3", "v4", "v5") if k in SPECS),
        default=[],
    )
    args = p.parse_args()
    for tag, path in args.register:
        register(args.root, tag, path)
    study = Study(args.root)
    if args.lock:
        study.select(args.lock)
    study.publish(args.final)


if __name__ == "__main__":
    main()
