"""Post hoc test. Suppress current semantic injection at high risk only.

The official held-out reports, policy and exports are read-only. A deterministic
policy can change only in episodes reaching the threshold. Replay all of those
from their original seed and verify the command prefix before comparing outcomes.
"""

import argparse
import os
from multiprocessing import Pipe
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from sgr.e2e import RECOVERY, RUN, digest, read, write
from sgr.e2e.checkpoint import load_export
from sgr.e2e.evaluate import check_row, references, sim_process
from sgr.e2e.network import Model
from sgr.e2e.policy import Policy
from sgr.e2e.prepare import groups
from sgr.e2e.report import TAGS, compare
from sgr.e2e.sim import distribute
from sgr.feedback import manifest_hash

RISK = 0.5
MODES = ("common", "rolling")


class Suppressed(Policy):
    def context(self, z, state, q):
        sem = super().context(z, state, q)
        if float(sem["fail"].sigmoid()) >= RISK:
            sem["residual"] = None
        return sem


def first(row):
    return next((v["step"] for v in row["events"] if v.get("risk", -1) >= RISK), None)


def data(done, name, ref, mode, replay=False):
    source = done["scores"][mode]
    tag = source["tag"]
    token = source["weights"]
    if replay:
        tag, token = version(mode, done)
    path = RUN / "eval" / tag / f"{name}.json"
    row = read(path)
    check_row(tag, ref, row, path, token)
    if row["rgb"] != ref["rgb"] or row["initial"] != ref["initial"]:
        raise ValueError("Mismatched initial state")
    return row, np.load(path.with_suffix(".npy"))


def version(mode, done):
    signature = manifest_hash(
        {"source": done["scores"][mode]["weights"], "suppress_above_or_equal": RISK}
    )
    return f"diagnostics/suppress-{mode}", signature


def replay(model, mode, done, refs, captions, rank, world):
    selected = {}
    for name, ref in refs.items():
        row = read(RUN / "eval" / TAGS[mode] / f"{name}.json")
        if first(row) is not None:
            selected[name] = ref
    tag, signature = version(mode, done)
    root = RUN / "eval" / tag
    root.mkdir(parents=True, exist_ok=True)
    assigned = distribute(selected, world)[rank]
    pending = []
    for name in assigned:
        if (root / f"{name}.json").exists():
            data(done, name, refs[name], mode, True)
        else:
            pending.append(name)
    if not pending:
        return
    md = load_export(model, "best-" + mode)
    if md["key"] != done["key"] or md["step"] != done["selected"][mode]:
        raise ValueError("Wrong export")
    policy = Suppressed(model, mode, signature, text=captions.__getitem__)
    local, remote = Pipe()
    log = RUN / "log" / f"suppress-{mode}-{rank}.log"
    with log.open("a") as f:
        worker = sim_process(rank, world, "heldout", f, tag=tag, conn=remote)
        remote.close()
        seen = []
        try:
            local.send(pending)
            while local.poll(600):
                kind, item = local.recv()
                if kind == "policy":
                    local.send(policy(item))
                elif kind == "case":
                    *_, matched = checked(done, item, refs[item], mode)
                    print(
                        mode, item, "matched" if matched else "prefix drift", flush=True
                    )
                    seen.append(item)
                elif kind == "done" and seen == pending and item == len(seen):
                    if worker.wait(timeout=90):
                        raise RuntimeError(f"See {log}")
                    return
                else:
                    raise ValueError("Unexpected simulator reply")
            raise TimeoutError(log)
        finally:
            local.close()
            if worker.poll() is None:
                worker.kill()
                worker.wait()


def checked(done, name, ref, mode):
    before, u = data(done, name, ref, mode)
    after, v = data(done, name, ref, mode, True)
    t = first(before)

    def risks(row):
        return [e.get("risk") for e in row["events"] if e["step"] <= t]

    if t is None:
        raise ValueError(f"No high risk observation at {name}")
    matched = (
        t == first(after)
        and risks(before) == risks(after)
        and np.array_equal(u[:t], v[:t])
    )
    return before, after, u, v, matched


def jump(u):
    i = np.flatnonzero((np.diff(u[:, 6::7], axis=0) > 0.5).any(1))
    return int(i[0] + 1) if len(i) else None


def report(done, refs):
    if digest(RECOVERY) != read(RECOVERY.with_suffix(".json"))["sha256"]:
        raise ValueError("Changed training labels")
    labels = load_file(RECOVERY)
    result = {
        "run": done["key"],
        "threshold": RISK,
        "jaw_step_gt": 0.5,
        "labels": {},
        "observed": {},
        "replays": {},
    }
    for split in ("train", "val"):
        r = groups(labels, split, "retry")
        c = groups(labels, split, "choice")

        def opening(q, u):
            return int(((u[:, 0, 6::7] - q[:, 6::7]) > 0.5).any(1).sum())

        result["labels"][split] = {
            "retries": len(r["q"][::3]),
            "open_retry": opening(r["q"][::3], r["u"][::3]),
            "choices": len(c["q"]),
            "open_nominal": opening(c["q"], c["nominal"]),
            "open_alternative": opening(c["q"], c["correction"]),
        }
    for mode in ("release", "initialized", "no_semantic", *MODES):
        rows = []
        pairs = []
        excluded = []
        gain_peaks = []
        loss_peaks = []
        for name, ref in refs.items():
            old, u = data(done, name, ref, mode)
            t = first(old)
            j = jump(u)
            events = old["events"]
            if len(events) < 6:
                raise ValueError("Insufficient decisions for fixed-window latency")
            if mode in MODES:
                base = read(RUN / "eval" / TAGS["release"] / f"{name}.json")
                if old["success"] != base["success"]:
                    peak = max(e["risk"] for e in events if "risk" in e)
                    (gain_peaks if old["success"] else loss_peaks).append(peak)
            rows.append(
                {
                    "steps": len(u),
                    "latency_ms": sum(e["latency_ms"] for e in events),
                    "latency_24_47_ms": sum(e["latency_ms"] for e in events[3:6]),
                    "ok": old["success"],
                    "high": t is not None,
                    "jump": j is not None,
                    "at_risk": j is not None
                    and any(
                        e["step"] == j and e.get("risk", -1) >= RISK
                        for e in old["events"]
                    ),
                    "immediate": j is not None and j == t,
                }
            )
            if mode in MODES and t is not None:
                _, new, _, v, matched = checked(done, name, ref, mode)
                if not matched:
                    length = min(len(u), len(v))
                    changes = np.where((u[:length] != v[:length]).any(1))[0]
                    excluded.append(
                        {
                            "case": name,
                            "seed": old["seed"],
                            "first_risk": t,
                            "new_risk": first(new),
                            "first_command_change": int(changes[0])
                            if len(changes)
                            else None,
                            "original": old["success"],
                            "suppressed": new["success"],
                        }
                    )
                    continue
                pairs.append(
                    {
                        "task": old["task"],
                        "start": old["start"],
                        "seed": old["seed"],
                        "rgb": old["rgb"],
                        "first_risk": t,
                        "prefix_equal": True,
                        "risk": next(e["risk"] for e in events if e["step"] == t),
                        "old_jaw_delta": (u[t, 6::7] - u[t - 1, 6::7]).tolist()
                        if t
                        else None,
                        "new_jaw_delta": (v[t, 6::7] - v[t - 1, 6::7]).tolist()
                        if t
                        else None,
                        "original": old["success"],
                        "suppressed": new["success"],
                        "old_jump": j,
                        "new_jump": jump(v),
                        "old_steps": len(u),
                        "new_steps": len(v),
                    }
                )
        measured = mode not in ("release", "no_semantic")
        result["observed"][mode] = {
            "n": len(rows),
            "commands": sum(x["steps"] for x in rows),
            "policy_seconds": sum(x["latency_ms"] for x in rows) / 1000,
            "median_latency_24_47_ms": float(
                np.median([x["latency_24_47_ms"] for x in rows])
            ),
            "gain_peaks_vs_release": gain_peaks if mode in MODES else None,
            "loss_peaks_vs_release": loss_peaks if mode in MODES else None,
            "high": sum(x["high"] for x in rows) if measured else None,
            "high_success": sum(x["ok"] and x["high"] for x in rows)
            if measured
            else None,
            "opening": sum(x["jump"] for x in rows),
            "opening_success": sum(x["ok"] and x["jump"] for x in rows),
            "at_risk": sum(x["at_risk"] for x in rows) if measured else None,
            "immediate": sum(x["immediate"] for x in rows) if measured else None,
        }
        if mode in MODES:
            result["replays"][mode] = {
                "step": done["selected"][mode],
                "old_openings": sum(r["old_jump"] is not None for r in pairs),
                "new_openings": sum(r["new_jump"] is not None for r in pairs),
                "effect": compare(pairs, "original", "suppressed"),
                "cases": pairs,
                "excluded": excluded,
            }
            print(mode, result["replays"][mode]["effect"])
    write(Path("results/e2e_risk.json"), result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    done = read(RUN / "done.json")
    run = read(RUN / "run.json")
    if run["key"] != done["key"]:
        raise ValueError("Run changed")
    cfg = run["identity"]["config"]
    refs, captions = references(cfg, "heldout")
    if args.report:
        report(done, refs)
        return
    rank = int(os.getenv("LOCAL_RANK", "0"))
    world = int(os.getenv("WORLD_SIZE", "1"))
    torch.cuda.set_device(rank)
    model = Model(torch.device("cuda", rank), cfg).eval()
    for mode in MODES:
        replay(model, mode, done, refs, captions, rank, world)


if __name__ == "__main__":
    main()
