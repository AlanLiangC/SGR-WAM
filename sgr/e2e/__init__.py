"""End-to-end FastWAM adaptation with action-conditioned semantic feedback."""

import hashlib
import json
import os
from pathlib import Path

CACHE = Path("cache/e2e")
RT = Path("cache/rt50")
RUN = Path(os.getenv("SGR_RUN", "runs/e2e"))
CONTROL = RT / "controls.npy"
INDEX = RT / "index.json"
TARGETS = Path("runs/spatial/targets.npz")
RECOVERY = Path("cache/generalization/mixed.safetensors")


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.partial")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    temp.replace(path)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def split(ep):
    return "val" if ep["id"] % 20 == 19 else "train"
