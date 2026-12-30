"""Freeze the tested spatial controller and verify its manifest for interactive play."""

import hashlib
import os
from pathlib import Path

import numpy as np

from ..robotwin.scene import save, sha
from . import RELEASE, manifest_hash
from .completion import FACTOR, MINIMUM, NEIGHBORS, QUANTILE, SPREAD, WINDOW, Completion
from .finish import Finish
from .native import parameters
from .scenes import read

FORMAT = "sgr-completion-v1"


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest(base):
    cache = base / "cache/rt50"
    folder = base / "runs"
    routing = folder / "branch/intent.safetensors"
    spatial = folder / "spatial"
    calibration = read(spatial / "calibration.json")
    index = read(cache / "index.json")
    gate, bias = parameters(folder / "centering")
    if bias.shape != (24, 2):
        raise ValueError("Wrong calibration shape")
    resources = [
        routing,
        spatial / "normalization.safetensors",
        spatial / "targets.npz",
        spatial / "calibration.json",
        folder / "centering/center.json",
        cache / "index.json",
    ]
    for k, v in calibration["runs"].items():
        src = spatial / "models" / k / "model.safetensors"
        if file_hash(src) != v["sha"]:
            raise ValueError("Wrong selected spatial model")
        resources.append(src)
    files = {str(p.relative_to(base)): file_hash(p) for p in resources}
    files["cache/rt50/controls.npy"] = index["control_sha256"]
    anchor = manifest_hash(
        {
            "models": calibration["runs"],
            "readout": calibration["chosen"]["grounded"],
            "intent": file_hash(routing),
        }
    )
    if anchor != read(folder / "pursuit/report.json")["online"]["signature"]:
        raise ValueError("Unexpected anchor weights")
    selected = [
        read(spatial / "models" / k / "done.json")
        for k in calibration["runs"]
        if k.startswith("goal-")
    ]
    if len(selected) != 2:
        raise ValueError("Expected both spatial seeds")
    # sha256 combines all component weights and the controls. The single base
    # WAM digest is also verified by the model worker before the first command.
    return {
        "format": FORMAT,
        "mode": "full",
        "opening": "direct",
        "release": RELEASE,
        "tasks": index["tasks"],
        "gate": gate,
        "anchor": anchor,
        "components": files,
        "weights_sha256": manifest_hash(files),
        "bytes": sum((base / name).stat().st_size for name in files),
        "parameters": sum(v["params"] for v in selected),
        "step": sum(v["history"][v["selected"] - 1]["step"] for v in selected),
        "epoch": selected[0]["selected"],
        "completion": {
            "length": WINDOW,
            "spread": SPREAD,
            "neighbors": NEIGHBORS,
            "quantile": QUANTILE,
            "factor": FACTOR,
            "minimum": MINIMUM,
        },
    }


class Live:
    """Each language string starts a fresh episode. Only the immutable bank is shared."""

    def __init__(self, request, info):
        base = Path(os.environ["SGR_ROOT"])
        if manifest(base) != info:
            raise ValueError("Changed spatial policy or components")
        self.request = request
        self.info = info
        self.bank = Completion(base / "cache/rt50")
        self.settings = parameters(base / "runs/centering")
        self.agent = None

    def __call__(self, msg):
        if isinstance(msg, str):
            self.agent = Finish(
                self.request, self.info["mode"], self.bank, *self.settings
            )
            if self.agent(msg) != RELEASE:
                raise ValueError("Different FastWAM weights")
            return self.info["weights_sha256"]
        if self.agent is None:
            raise ValueError("Missing prompt")
        rgb, q = msg
        block, event = self.agent((np.asarray(rgb), q))
        if self.agent.controller.anchor["signature"] != self.info["anchor"]:
            raise ValueError("Different spatial weights")
        return block, event


def main():
    base = Path.cwd()
    root = base / "runs/completion"
    root.mkdir(exist_ok=True, parents=True)
    path = root / "policy.json"
    info = manifest(base)
    if path.is_file() and read(path) != info:
        raise ValueError("Cannot overwrite frozen policy")
    save(path, info)
    print("Frozen", sha(path.read_bytes()), "inputs", info["weights_sha256"])


if __name__ == "__main__":
    main()
