"""Paired, resumable rollouts on native RoboTwin. Validate every saved transition."""

import gc
import subprocess
from multiprocessing import Pipe

import torch

from ..e2e import RUN, read
from ..e2e.evaluate import check_row, references, synchronize_result
from ..e2e.policy import Policy as Release
from ..e2e.sim import distribute
from ..feedback import RELEASE
from .policy import Policy
from .simulator import worker


def check_case(model, tag, mode, ref, path, signature):
    row = read(path)
    check_row(tag, ref, row, path, signature)
    if (
        row["initial"] != ref["initial"]
        or row["rgb"] != ref["rgb"]
        or row["resets"]
        or row["corrected"]
    ):
        raise ValueError(f"Changed start or extra controller: {path}")
    if mode == "release":
        return
    for j, e in enumerate(row["events"]):
        expected = model.solver.counts(j == 0)
        if (
            not e["proposed"]
            or e.get("cold") != (j == 0)
            or any(e[k] != v for k, v in expected.items())
            or ("risk" in e) != (mode != "no_semantic")
            or not 0 <= e.get("risk", 0) <= 1
        ):
            raise ValueError(f"Wrong solver at {path}, tick {j}")


def play(model, pending, refs, captions, tag, panel, mode, signature, rank, world):
    torch.cuda.empty_cache()
    policy = (
        Release(model, "release", signature, text=captions.__getitem__)
        if mode == "release"
        else Policy(
            model, signature, captions.__getitem__, ablate=mode == "no_semantic"
        )
    )
    local, remote = Pipe()
    file = RUN / f"log/eval-{tag}-{rank}.log"
    with file.open("a") as log:
        proc = worker(RUN, rank, world, panel, log, tag=tag, conn=remote)
        remote.close()
        completed = []
        try:
            local.send(pending)
            while local.poll(600):
                kind, item = local.recv()
                if kind == "policy":
                    local.send(policy(item))
                elif kind == "case":
                    path = RUN / f"eval/{tag}/{item}.json"
                    check_case(model, tag, mode, refs[item], path, signature)
                    completed.append(item)
                elif kind == "done" and completed == pending and item == len(pending):
                    if proc.wait(timeout=90):
                        raise RuntimeError(f"Simulator error, see {file}")
                    return
                else:
                    raise ValueError("Unexpected simulator response")
            raise TimeoutError(f"Simulator stalled, see {file}")
        except EOFError as e:
            raise RuntimeError(f"Simulator disconnected, see {file}") from e
        finally:
            local.close()
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def rollout_panel(model, tag, panel, mode, step, signature, rank, world):
    refs, captions = references(model.config, panel)
    if mode not in ("release", "no_semantic", model.config["architecture"]):
        raise ValueError("Controller not part of this experiment")
    if mode == "release" and (step != 0 or signature != RELEASE):
        raise ValueError("Wrong release weights")
    report = RUN / "reports" / (tag + ".json")
    if report.is_file():
        old = read(report)
        if (old["weights"], old["mode"], old["step"]) != (signature, mode, step):
            raise ValueError(f"A different policy already used {tag}")
    pending = []
    for key in distribute(refs, world)[rank]:
        path = RUN / f"eval/{tag}/{key}.json"
        if path.is_file():
            check_case(model, tag, mode, refs[key], path, signature)
        else:
            pending.append(key)
    if pending:
        gc.collect()
        play(model, pending, refs, captions, tag, panel, mode, signature, rank, world)
        torch.cuda.empty_cache()
    return synchronize_result(tag, panel, mode, step, signature, refs, rank, world)
