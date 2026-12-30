"""Paired reset-only REACT experiment on the archived rolling checkpoint."""

import argparse
import os
from multiprocessing import Pipe
from pathlib import Path

import numpy as np
import torch
from nomoswam.semantic.rt_wam import prefill

from sgr import react
from sgr.e2e import RUN, digest, read, write
from sgr.e2e.checkpoint import identity, load_export
from sgr.e2e.evaluate import check_row, references, sim_process
from sgr.e2e.network import Model
from sgr.e2e.policy import Policy, noise
from sgr.e2e.report import compare
from sgr.e2e.sim import distribute
from sgr.feedback import manifest_hash, stair
from sgr.feedback.rolling import denoise

PANEL = "heldout"
TAG = "diagnostics/react-reset-3427"


class ResetPolicy(Policy):
    def proposal(self, z, state, q, event):
        if self.state is not None:
            return super().proposal(z, state, q, event)
        if self.t != 0 or self.model.config["substeps"] != 1:
            raise ValueError("This comparison requires one update per block")
        cache = prefill(self.core, z[:, :, None], state, self.text)
        sem = self.context(z, state, q)
        event["risk"] = float(sem["fail"].sigmoid())
        event["euler_steps"] = stair.BLOCKS
        event["discarded"] = stair.BLOCKS - 1

        def update(x):
            return denoise(self.core, (cache, sem["residual"]), x, 1, False)

        self.state = react.warm_start(
            self.model.norm(q, "action"),
            noise(self.device, self.t, stair.LENGTH),
            noise(self.device, 48219, stair.LENGTH - stair.PERIOD),
            update,
        )
        out = self.model.codec.decode(self.state[0, : stair.PERIOD].cpu().numpy())
        if not np.isfinite(out).all():
            raise ValueError("Invalid warm-up output")
        return out


def verified(name, ref, tag, signature):
    path = RUN / "eval" / tag / f"{name}.json"
    row = read(path)
    check_row(tag, ref, row, path, signature)
    if (
        row["initial"] != ref["initial"]
        or row["rgb"] != ref["rgb"]
        or row["resets"]
        or row["corrected"]
    ):
        raise ValueError(f"Changed start or extra controller at {path}")
    for i, e in enumerate(row["events"]):
        if (
            not e["proposed"]
            or e["euler_steps"] != (1 if i else stair.BLOCKS)
            or not 0 <= e["risk"] <= 1
        ):
            raise ValueError(f"Invalid schedule at {path}")
    return row, np.load(path.with_suffix(".npy"))


def evaluate(md, refs, captions, signature):
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    folder = RUN / "eval" / TAG
    folder.mkdir(parents=True, exist_ok=True)
    pending = []
    for name in distribute(refs, world)[rank]:
        if (folder / f"{name}.json").exists():
            verified(name, refs[name], TAG, signature)
        else:
            pending.append(name)
    if not pending:
        return
    torch.cuda.set_device(rank)
    model = Model(torch.device("cuda", rank), md["config"]).eval()
    if load_export(model, "best-rolling") != md:
        raise ValueError("Changed rolling export")
    policy = ResetPolicy(model, "rolling", signature, text=captions.__getitem__)
    local, remote = Pipe()
    with (RUN / "log" / f"react-reset-{rank}.log").open("a") as log:
        worker = sim_process(rank, world, PANEL, log, tag=TAG, conn=remote)
        remote.close()
        completed = []
        try:
            local.send(pending)
            while local.poll(600):
                kind, item = local.recv()
                if kind == "policy":
                    local.send(policy(item))
                elif kind == "case":
                    row, _ = verified(item, refs[item], TAG, signature)
                    completed.append(item)
                    print(item, row["success"], row["steps"], flush=True)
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


def report(md, refs, signature, baseline):
    rows = []
    for name, ref in refs.items():
        old, a = verified(name, ref, baseline["tag"], baseline["weights"])
        new, b = verified(name, ref, TAG, signature)
        if (
            new["events"][0]["discarded"] != 3
            or old["events"][0]["risk"] != new["events"][0]["risk"]
        ):
            raise ValueError("Unexpected prefill or reset")
        row = {k: ref[k] for k in ("task", "start", "seed", "rgb")}
        row.update(
            rolling=old["success"],
            react_reset=new["success"],
            rolling_steps=len(a),
            react_steps=len(b),
            first_changed=not np.array_equal(a[:8], b[:8]),
        )
        rows.append(row)
    result = {
        "run": md["key"],
        "step": md["step"],
        "weights": md["sha"],
        "baseline": baseline["tag"],
        "tag": TAG,
        "signature": signature,
        "first_changed": sum(r["first_changed"] for r in rows),
        "paired": compare(rows, "rolling", "react_reset"),
    }
    print(result)
    write(Path("results/e2e_react.json"), {**result, "records": rows})


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("command", choices=("evaluate", "report"))
    args = cmd.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    done = read(RUN / "done.json")
    md = read(RUN / "models/best-rolling/model.json")
    base = done["scores"]["rolling"]
    if (
        md["step"] != 3427
        or md["step"] != base["step"]
        or md["key"] != done["key"]
        or done["key"] != manifest_hash(identity())
        or base["panel"] != PANEL
    ):
        raise ValueError("Expected the original rolling evaluation")
    refs, captions = references(md["config"], PANEL)
    signature = manifest_hash(
        {"sha": md["sha"], "reset": digest(react.__file__), "runner": digest(__file__)}
    )
    if args.command == "evaluate":
        return evaluate(md, refs, captions, signature)
    report(md, refs, signature, base)


if __name__ == "__main__":
    main()
