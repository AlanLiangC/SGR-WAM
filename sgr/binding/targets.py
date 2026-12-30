"""Camera-plane and metric training targets derived from demonstration commands only."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from .evaluate import read
from .outcomes import Hands


def project_head(hands):
    # ALOHA base in the head camera frame, from the deployment calibration.
    # 90 degree base yaw, head optical axis (0,0.6,-0.8), vertical FoV 37 deg.
    x, y, z = np.moveaxis(hands, -1, 0)
    right = -y + 0.032
    ahead = x - 0.65 + 0.45
    up = z - 1.35
    depth = 0.6 * ahead - 0.8 * up
    scale = depth.clip(0.05) * np.tan(np.deg2rad(37 / 2))
    uv = np.stack(
        (0.5 + 0.375 * right / scale, 0.5 - 0.5 * (0.8 * ahead + 0.6 * up) / scale), -1
    )
    return uv


def prepare(out):
    base = Path("cache/rt50")
    meta = read(base / "index.json")
    with (base / "controls.npy").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != meta["control_sha256"]:
        raise ValueError("Unexpected demonstration cache")
    h = Hands()
    cmd = np.load(base / "controls.npy", mmap_mode="r")[:, :14]
    pose = np.array([h(q) for q in cmd], np.float32)
    uv = project_head(pose).astype(np.float32)
    if not np.isfinite(uv).all():
        raise ValueError("Non-finite projection")
    out.mkdir(exist_ok=True, parents=True)
    np.savez(out / "targets.npz", digest=digest, pose=pose, uv=uv)
    print(
        "Projected hands",
        pose.shape,
        "in frame",
        np.mean(((uv > 0) & (uv < 1)).all(-1)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/spatial"))
    prepare(p.parse_args().root)
