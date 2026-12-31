"""Preparation of spatial queries for the prior."""

import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from ..large.prepare import SHAPE, latent_file, latent_root
from ..large.vision import compact, unpack
from .evaluate import read, sha, views
from .model import PERIOD, project

KINDS = ("direct", "match", "command", "coupled")
TEMPERATURES = (0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128)


def interpolate(q, knots):
    """Put all readouts on exactly the same 50 Hz execution grid."""
    left = torch.cat([q[:, None], knots[:, :-1]], 1)
    w = torch.arange(1, PERIOD + 1, device=q.device, dtype=q.dtype) / PERIOD
    return torch.lerp(
        left[:, :, None], knots[:, :, None], w[None, None, :, None]
    ).flatten(1, 2)


def validation_images(meta, starts, device, *, tick=0):
    episodes = {e["start"]: e for e in meta["episodes"]}
    base = latent_root()

    def frame(idx):
        e = episodes[idx]
        data = latent_file(base, e["id"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != e["sha256"]:
            raise ValueError("Invalid image cache")
        return np.frombuffer(data, dtype=np.uint16).reshape(-1, *SHAPE)[tick]

    with ThreadPoolExecutor(8) as pool:
        bank = np.stack(list(pool.map(frame, starts)))
    x = torch.from_numpy(bank).view(torch.bfloat16).to(device)
    return project(unpack(compact(x))).float()


def first_states(root, tasks, device):
    scenes = sorted((root / "scenes/generation").glob("*/*/scene.json"))
    rgb, q, ids = [], [], []
    for path in scenes:
        row = read(path)
        img = np.load(path.with_name("rgb.npy"))
        with np.load(path.with_name("initial.npz")) as data:
            joints = data["q"]
        if sha(img) != row["rgb"] or sha(joints) != row["initial"]["q"]:
            raise ValueError("Initial observations changed")
        rgb.append(img)
        q.append(joints)
        ids.append((row["task"], row["start"]))
    if ids != [(t, s) for t in sorted(tasks) for s in (1280000, 1280100)]:
        raise ValueError("Unexpected holdout set")
    return ids, views(root, rgb, device), torch.tensor(np.stack(q), device=device)
