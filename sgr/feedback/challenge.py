"""Pre-specify the normal-task controls, then freeze the comparison before evaluation."""

import argparse
from pathlib import Path

import numpy as np

from ..large.train import digest, write
from .contact import CLOSED
from .report import SPECS, Study, register
from .scenes import CONFIG, read
from .variant import variant


def motion_floor(cache):
    """The least motion seen in a complete 64+8 step contact window of the release."""
    index = read(cache / "index.json")
    path = cache / "controls.npy"
    if digest(path) != index["control_sha256"]:
        raise ValueError("Invalid release trajectories")
    controls = np.load(path, mmap_mode="r")
    scale = np.asarray(index["stats"]["scale"])
    q = controls[:, :14]
    offset = np.arange(len(q)) - np.repeat(
        [ep["start"] for ep in index["episodes"]], [ep["n"] for ep in index["episodes"]]
    )
    ids = np.flatnonzero(
        (offset >= 8) & (q[:, 6::7].min(1) < CLOSED) & (controls[:, 350] >= 8)
    )
    if not len(ids):
        raise ValueError("No complete contact windows for calibration")
    values = []
    for j in range(0, len(ids), 8192):
        i = ids[j : j + 8192]
        history = q[i[:, None] - np.arange(1, 9)]
        future = controls[i, 112:126]
        seq = np.concatenate([history, future[:, None]], axis=1)
        values.append(np.abs((seq - q[i, None]) / scale).mean(-1).max(1))
    floor = float(np.concatenate(values).min())
    if not 0 < floor < 1:
        raise ValueError("Unusable motion threshold")
    return {
        "windows": len(ids),
        "threshold": floor,
        "controls": index["control_sha256"],
    }


def model(root, tag, source, **changes):
    dst = root / "variants" / tag
    if not (dst / "policy.json").exists():
        variant(source, dst, **changes)
    else:
        from . import manifest_hash

        expected = read(source / "policy.json")
        actual = read(dst / "policy.json")
        if actual["variant_of"] != manifest_hash(expected):
            raise ValueError(f"Changed source of {tag}")
        for key, required in changes.items():
            if key in ("temperature", "refresh", "stride"):
                actual_value = actual.get("sampling", {}).get(key)
            else:
                actual_value = actual.get(key)
            if actual_value != required:
                raise ValueError(f"Unexpected {key} for {tag}")
    register(root, tag, f"variants/{tag}")


def priors(root, previous):
    source = previous / read(previous / "selected-v3.json")["path"]
    model(root, "original", source)
    model(root, "refresh", source, verification="off", refresh=True)
    model(root, "cool", source, verification="off", temperature=0.5)
    model(root, "short", source, verification="off", stride=16)


def candidates(root, cache):
    study = Study(root)
    prior = study.prior()
    sampling = study.sampling(prior)
    source = root / "goal" / read(root / "goal/completed.json")["best"]["path"]
    calibration = motion_floor(cache)
    write(root / "motion.json", calibration)
    floor = calibration["threshold"]
    model(root, "goal", source, confirm=2, **sampling)
    model(root, "regulated", source, confirm=3, motion_floor=floor, **sampling)
    model(root, "steady", source, stalled_only=True, motion_floor=floor, **sampling)
    print(
        "Development candidates", SPECS["v5"], "nominal", prior, "motion", calibration
    )


def diagnostics(root):
    study = Study(root)
    sampling = study.sampling(study.prior())
    floor = read(root / "motion.json")["threshold"]
    for tag in ("vision", "natural"):
        source = root / tag / read(root / tag / "completed.json")["best"]["path"]
        model(root, tag, source, confirm=3, motion_floor=floor, **sampling)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["priors", "candidates", "diagnostics"])
    p.add_argument("--root", type=Path, default=Path("runs/generalization"))
    p.add_argument("--cache", type=Path, default=Path("cache/rt50"))
    p.add_argument("--previous", type=Path, default=Path("runs/feedback"))
    args = p.parse_args()
    if CONFIG.stem != "generalization":
        p.error("Set SGR_FEEDBACK_STUDY=generalization")
    if args.stage == "priors":
        priors(args.root, args.previous)
    elif args.stage == "diagnostics":
        diagnostics(args.root)
    else:
        candidates(args.root, args.cache)


if __name__ == "__main__":
    main()
