"""Make a traceable evaluation-only variant without changing any learned tensors."""

import argparse
import json
import shutil
from pathlib import Path

from ..large.train import digest, write
from . import RELEASE, manifest_hash


def variant(source, output, **changes):
    meta = json.loads((source / "policy.json").read_text())
    weight = source / "policy.safetensors"
    if (
        meta.get("format")
        not in ("sgr-feedback-v3", "sgr-feedback-v4", "sgr-feedback-v5")
        or meta.get("release") != RELEASE
        or digest(weight) != meta["weights_sha256"]
    ):
        raise ValueError("Unverified model")
    info = dict(meta, variant_of=manifest_hash(meta))
    for k, v in changes.items():
        if v is None:
            continue
        if k == "steps" and "rolling" in meta and v > 0:
            info["rolling"] = dict(meta["rolling"], steps=v)
        elif "rolling" not in meta and (
            k == "temperature"
            and 0 < v <= 1.5
            or k == "refresh"
            and isinstance(v, bool)
            or k == "stride"
            and v in (8, 16, 24)
        ):
            info.setdefault("sampling", {})[k] = v
        elif (
            k == "threshold"
            and 0 < v <= 1
            or k == "threshold_age"
            and v > 0
            or k == "verification"
            and v in ("joint", "current", "future", "off")
            or k == "confirm"
            and v in (1, 2, 3)
            or k == "motion_floor"
            and 0 < v < 1
            or k == "stalled_only"
            and isinstance(v, bool)
        ):
            info[k] = v
        else:
            raise ValueError("Unexpected parameter or value")
    output.mkdir(parents=True, exist_ok=False)
    # A replay variant must remain usable even if the training run is archived.
    shutil.copyfile(weight, output / weight.name)
    write(output / "policy.json", info)
    return manifest_hash(info)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int)
    p.add_argument("--threshold", type=float)
    p.add_argument("--age", type=int)
    p.add_argument("--confirm", type=int)
    p.add_argument("--temperature", type=float)
    p.add_argument("--refresh", action="store_true", default=None)
    p.add_argument("--stride", type=int)
    p.add_argument("--verification", choices=["joint", "current", "future", "off"])
    a = p.parse_args()
    print(
        variant(
            a.model,
            a.out,
            steps=a.steps,
            threshold=a.threshold,
            threshold_age=a.age,
            temperature=a.temperature,
            refresh=a.refresh,
            stride=a.stride,
            confirm=a.confirm,
            verification=a.verification,
        )
    )


if __name__ == "__main__":
    main()
