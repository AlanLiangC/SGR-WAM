"""Paired, inference-only RoboTwin pilot. Run via scripts/e2e_oneflow.sh."""

import argparse
import os
from multiprocessing import Pipe
from pathlib import Path

import numpy as np
import torch

from sgr import oneflow
from sgr.e2e import RUN, digest, read, write
from sgr.e2e.checkpoint import load_export
from sgr.e2e.evaluate import check_row, references, sim_process
from sgr.e2e.network import Model
from sgr.e2e.policy import Policy
from sgr.e2e.report import compare
from sgr.e2e.sim import distribute
from sgr.feedback import manifest_hash
from sgr.oneflow import ADVANCE, HORIZON, STAGES, OneFlowPolicy

PANEL = "monitor"
MODES = ("oneflow", "serial")


def preflight(model):
    """Check first output, shifted noise, cold/warm calls and episode boundaries."""
    root = Path("runs/generation/scenes/generation/grab_roller/1280000")
    prompt = read(root / "scene.json")["instruction"]
    obs = np.load(root / "rgb.npy"), np.load(root / "initial.npz")["q"]
    base = Policy(model, "common", "check")
    base(prompt)
    expected = base(obs)[0]
    policies = [
        OneFlowPolicy(model, "check", text=base.language, serial=b)
        for b in (False, True)
    ]
    for policy in policies:
        policy(prompt)
        first, cold = policy(obs)
        second, warm = policy(obs)
        np.testing.assert_array_equal(first, expected)
        if not cold["cold"] or warm["cold"] or cold["action_forward_calls"] != STAGES:
            raise ValueError("Incorrect initialization")
        if warm["action_forward_calls"] != (STAGES if policy.serial else 1):
            raise ValueError("Incorrect warm call count")
        policy(prompt)
        np.testing.assert_array_equal(first, policy(obs)[0])
        np.testing.assert_array_equal(second, policy(obs)[0])
    history = policies[0].sampler.history
    if history.shape != (STAGES + 1, 1, HORIZON, 14) or history.dtype != torch.float32:
        raise ValueError("Incorrect warm state")
    torch.testing.assert_close(history[0], policies[1].source.float(), rtol=0, atol=0)
    print("First block, shifted noise, warm pass and reset verified", flush=True)


def trial(md, mode):
    tag = f"diagnostics/oneflow-{md['step']}/{mode}"
    signature = manifest_hash(
        {
            "mode": mode,
            "weights": md["sha"],
            "oneflow": os.environ["SGR_ONEFLOW_REV"],
            "adapter": digest(Path(oneflow.__file__)),
            "panel": PANEL,
        }
    )
    return tag, signature


def verified(name, ref, tag, signature):
    path = RUN / "eval" / tag / f"{name}.json"
    row = read(path)
    check_row(tag, ref, row, path, signature)
    if (
        row["rgb"] != ref["rgb"]
        or row["initial"] != ref["initial"]
        or row["corrected"]
        or row["resets"]
    ):
        raise ValueError(f"Different initial state or external corrections in {path}")
    return row, np.load(path.with_suffix(".npy"))[: 2 * ADVANCE]


def evaluate(model, md, mode, assigned, refs, captions, rank, world):
    tag, signature = trial(md, mode)
    folder = RUN / "eval" / tag
    folder.mkdir(parents=True, exist_ok=True)
    pending = []
    for name in assigned:
        if (folder / f"{name}.json").exists():
            verified(name, refs[name], tag, signature)
        else:
            pending.append(name)
    if not pending:
        return
    policy = OneFlowPolicy(
        model, signature, text=captions.__getitem__, serial=mode == "serial"
    )
    local, remote = Pipe()
    with (RUN / f"log/oneflow-{mode}-{rank}.log").open("a") as log:
        worker = sim_process(rank, world, PANEL, log, tag=tag, conn=remote)
        remote.close()
        completed = []
        try:
            local.send(pending)
            while local.poll(600):
                kind, item = local.recv()
                if kind == "policy":
                    local.send(policy(item))
                elif kind == "case":
                    row, _ = verified(item, refs[item], tag, signature)
                    print(mode, item, row["success"], row["steps"], flush=True)
                    completed.append(item)
                elif kind == "done" and completed == pending and item == len(pending):
                    if worker.wait(timeout=90):
                        raise RuntimeError(f"Simulator failed. See {log.name}")
                    return
                else:
                    raise ValueError("Unexpected simulator response")
            raise TimeoutError(log.name)
        finally:
            local.close()
            if worker.poll() is None:
                worker.kill()
                worker.wait()


def report(md, refs):
    stage = read(RUN / f"validation/step-{md['step']:07}.json")
    if stage["replica"] != md["replica"] or stage["key"] != md["key"]:
        raise ValueError("Reference weights differ")
    trials = {k: trial(md, k) for k in MODES}
    for key in ("common", "rolling"):
        item = stage[key]
        trials[key] = (item["tag"], item["weights"])
    rows = []
    for name, ref in refs.items():
        row = {k: ref[k] for k in ("task", "start", "seed", "rgb")}
        starts = {}
        risk = {}
        for mode, (tag, signature) in trials.items():
            record, starts[mode] = verified(name, ref, tag, signature)
            events = record["events"]
            if mode in MODES:
                for i, e in enumerate(events):
                    n = STAGES if not i or mode == "serial" else 1
                    if (
                        (e["cold"], e["action_forward_calls"], e["action_rows"])
                        != (not i, n, STAGES)
                        or not e["proposed"]
                        or not 0 <= e["risk"] <= 1
                    ):
                        raise ValueError("Incorrect solver or missing feedback")
            row[mode] = record["success"]
            row[mode + "_steps"] = record["steps"]
            row[mode + "_policy_ms"] = sum(e["latency_ms"] for e in events)
            # Exclude the first 24 commands. Match the same following 24 across methods.
            if record["steps"] < 48:
                raise ValueError("The comparison window requires 48 commands")
            ms = [e["latency_ms"] for e in events]
            row[mode + "_cold_ms"] = ms[0]
            row[mode + "_24_ms"] = sum(ms[3:6])
            if mode in MODES:
                row[mode + "_warm_ms"] = float(np.median(ms[1:]))
                risk[mode] = events[1]["risk"]
        for key in MODES:
            np.testing.assert_array_equal(
                starts[key][:ADVANCE], starts["common"][:ADVANCE]
            )
        row["same_risk_at_8"] = risk["serial"] == risk["oneflow"]
        row["changed_second_block"] = not np.array_equal(
            starts["serial"][ADVANCE:], starts["oneflow"][ADVANCE:]
        )
        rows.append(row)
    summary = {
        "run": md["key"],
        "weights": md["sha"],
        "step": md["step"],
        "oneflow_revision": os.environ["SGR_ONEFLOW_REV"],
        "panel": PANEL,
        "episodes": len(rows),
        "tasks": len({r["task"] for r in rows}),
        "archived_modes": ["common", "rolling"],
        "horizon": HORIZON,
        "replan_every": {k: 24 if k == "common" else ADVANCE for k in trials},
        "matched_first_block": ["common", *MODES],
        "same_risk_at_8": sum(r["same_risk_at_8"] for r in rows),
        "changed_second_block": sum(r["changed_second_block"] for r in rows),
        "tags": trials,
        "success": {k: sum(r[k] for r in rows) for k in trials},
        "paired_vs": {k: compare(rows, k, "oneflow") for k in trials if k != "oneflow"},
        "median_24_47_ms": {
            k: float(np.median([r[k + "_24_ms"] for r in rows])) for k in trials
        },
        "total_policy_s": {
            k: sum(r[k + "_policy_ms"] for r in rows) / 1000 for k in trials
        },
        "total_commands": {k: sum(r[k + "_steps"] for r in rows) for k in trials},
        "cold_call_ms": {
            k: float(np.median([r[k + "_cold_ms"] for r in rows])) for k in MODES
        },
        "warm_call_ms": {
            k: float(np.median([r[k + "_warm_ms"] for r in rows])) for k in MODES
        },
    }
    print(summary)
    write(Path("results/e2e_oneflow.json"), {**summary, "records": rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "evaluate", "report"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    done = read(RUN / "done.json")
    md = read(RUN / "models/best-common/model.json")
    if md["key"] != done["key"] or md["step"] != done["selected"]["common"]:
        raise ValueError("Unverified common-clock export")
    refs, captions = references(md["config"], PANEL)
    if args.command == "report":
        return report(md, refs)
    rank = int(os.getenv("LOCAL_RANK", "0"))
    world = int(os.getenv("WORLD_SIZE", "1"))
    torch.cuda.set_device(rank)
    model = Model(torch.device("cuda", rank), md["config"]).eval()
    if load_export(model, "best-common") != md:
        raise ValueError("Model changed")
    preflight(model)
    if args.command == "evaluate":
        assigned = distribute(refs, world)[rank]
        for mode in MODES if rank % 2 == 0 else MODES[::-1]:
            evaluate(model, md, mode, assigned, refs, captions, rank, world)


if __name__ == "__main__":
    main()
