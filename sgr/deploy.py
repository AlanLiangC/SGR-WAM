"""Publish the measured SGR-WAM and serve the exact OneFlow stream policy."""

import argparse
from multiprocessing.connection import Connection

from .e2e import INDEX, RUN, digest, read, write
from .feedback import RELEASE, manifest_hash
from .streams import config, run_dir


def descriptor():
    """Only select a completed joint export tied to a verified native panel."""
    if RUN.resolve() != run_dir("oneflow").resolve() or RUN.is_symlink():
        raise ValueError("Expected the SGR-WAM OneFlow run")
    folder = RUN / "models/best"
    meta = read(folder / "model.json")
    run = read(RUN / "run.json")
    done = read(RUN / "done.json")
    report = read(RUN / "reports/heldout.json")
    tasks = read(INDEX)["tasks"]
    identity = run["identity"]
    cfg = config("oneflow")
    step = done["selected"]
    phase = next(p for p in run["plan"]["phases"] if p["start"] < step <= p["stop"])
    signature = manifest_hash(
        dict(mode="oneflow", step=step, replica=meta["replica"], training=run["key"])
    )
    score = done["scores"]["trained"]
    rows = report["records"]
    if (
        not (manifest_hash(identity) == run["key"] == done["key"] == meta["key"])
        or not (cfg == identity["config"] == meta["config"])
        or done["architecture"] != "oneflow"
        or done["step"] != run["plan"]["total"]
        or meta["format"] != "sgr-e2e-1"
        or meta["release"] != RELEASE
        or phase["name"] != "joint"
        or not (step == meta["step"] == score["step"])
        or score["weights"] != signature
        or score["tag"] != "heldout"
        or score["mode"] != "oneflow"
        or score["verified"] is not True
        or not all(report[k] == v for k, v in score.items())
        or len(rows) != score["total"]
        or len({(r["task"], r["start"]) for r in rows}) != len(rows)
        or sum(r["success"] for r in rows) != score["success"]
        or {r["task"] for r in rows} != set(tasks)
        or (folder / "model.safetensors").stat().st_size != meta["bytes"]
    ):
        raise ValueError("Checkpoint, training run and evaluation disagree")
    return {
        "format": "sgr-oneflow-v1",
        "mode": "oneflow",
        "opening": "direct",
        "key": run["key"],
        "weights_sha256": meta["sha"],
        "model_manifest": digest(folder / "model.json"),
        "evaluation": signature,
        "step": step,
        "epoch": phase["epoch"] - 1,
        "tasks": tasks,
        "parameters": sum(run["parameters"].values()),
        "bytes": meta["bytes"],
        "release": RELEASE,
        "period": cfg["solver"]["period"],
        "horizon": 32,
    }


def publish():
    folder = RUN / "models/best"
    info = descriptor()
    if digest(folder / "model.safetensors") != info["weights_sha256"]:
        raise ValueError("Model bytes have changed")
    write(folder / "policy.json", info)
    print("SGR-WAM · OneFlow", info["step"], folder, info["weights_sha256"])


def load_policy():
    """The only live inputs are text, three RGB observations and measured joints."""
    import torch
    from nomoswam.semantic.rt_wam import verify_files
    from .e2e.checkpoint import load_export
    from .feedback.foundation import Text
    from .streams.bundle import experiment
    from .streams.network import Model
    from .streams.policy import Policy

    info = descriptor()
    if info != read(RUN / "models/best/policy.json"):
        raise ValueError("Different deployment metadata")
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_device(0)
    cfg = config("oneflow")
    current, _ = experiment(cfg)
    original = read(RUN / "run.json")["identity"]
    # A new device may replay a checkpoint. It may not alter training provenance.
    for key, value in original.items():
        if key != "gpu" and current[key] != value:
            raise ValueError(f"Runtime differs from the published model in {key}")
    verify_files()
    model = Model(torch.device("cuda", 0), cfg)
    row = load_export(model, "best")
    if row["sha"] != info["weights_sha256"] or row["key"] != info["key"]:
        raise ValueError("Loaded a different checkpoint")
    return Policy(model.eval(), row["sha"], Text())


def serve(fd):
    with Connection(fd) as channel:
        policy = load_policy()
        while True:
            try:
                msg = channel.recv()
            except EOFError:
                return
            if msg is None:
                return
            channel.send(policy(msg))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("publish")
    sub.add_parser("serve").add_argument("fd", type=int)
    args = parser.parse_args()
    if args.command == "publish":
        publish()
    else:
        serve(args.fd)
