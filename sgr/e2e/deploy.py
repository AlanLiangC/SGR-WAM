"""Publish one measured rolling model and serve the same policy in the workbench."""

import argparse
from multiprocessing.connection import Connection
from pathlib import Path

from ..feedback import RELEASE, manifest_hash
from . import INDEX, RUN, digest, read, write


def descriptor(root):
    model = root / "models/best-rolling"
    run = read(root / "run.json")
    done = read(root / "done.json")
    meta = read(model / "model.json")
    step = done["selected"]["rolling"]
    expected = manifest_hash(
        {
            "mode": "rolling",
            "step": step,
            "replica": meta["replica"],
            "substeps": meta["config"]["substeps"],
        }
    )
    if (
        meta["format"] != "sgr-e2e-1"
        or meta["release"] != RELEASE
        or meta["key"] != run["key"]
        or done["key"] != run["key"]
        or done["step"] != run["plan"]["total"]
        or step != meta["step"]
        or step != done["scores"]["rolling"]["step"]
        or done["scores"]["rolling"]["weights"] != expected
        or meta["config"] != run["identity"]["config"]
        or (model / "model.safetensors").stat().st_size != meta["bytes"]
    ):
        raise ValueError("The selected model differs from the measured rolling policy")
    phase = next(p for p in run["plan"]["phases"] if p["start"] < step <= p["stop"])
    if phase["name"] != "joint":
        raise ValueError("Expected a joint checkpoint")
    return {
        "format": "sgr-e2e-1",
        "mode": "rolling",
        "opening": "direct",
        "key": run["key"],
        "weights_sha256": meta["sha"],
        "model_manifest": digest(model / "model.json"),
        "step": step,
        "epoch": phase["epoch"] - 1,
        "tasks": read(INDEX)["tasks"],
        "parameters": sum(run["parameters"].values()),
        "bytes": meta["bytes"],
        "release": RELEASE,
    }


def publish():
    model = RUN / "models/best-rolling"
    info = descriptor(RUN)
    if digest(model / "model.safetensors") != info["weights_sha256"]:
        raise ValueError("Refusing to register a damaged checkpoint")
    write(model / "policy.json", info)


def serve(path, fd):
    import torch
    from nomoswam.semantic.rt_wam import verify_files

    from .checkpoint import load_export
    from .network import Model
    from .policy import Policy

    if path.resolve() != (RUN / "models/best-rolling").resolve():
        raise ValueError("Only the registered rolling checkpoint may be served")
    info = descriptor(RUN)
    if info != read(path / "policy.json"):
        raise ValueError("Deployment metadata mismatch")
    verify_files()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(12)
    config = read(path / "model.json")["config"]
    model = Model(torch.device("cuda", 0), config)
    meta = load_export(model, "best-rolling")
    if meta["sha"] != info["weights_sha256"]:
        raise ValueError("Changed deployment weights")
    policy = Policy(model, "rolling", meta["sha"])
    with Connection(fd) as conn:
        while True:
            try:
                message = conn.recv()
            except EOFError:
                break
            if message is None:
                break
            conn.send(policy(message))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path)
    ap.add_argument("fd", type=int)
    args = ap.parse_args()
    serve(args.model, args.fd)
