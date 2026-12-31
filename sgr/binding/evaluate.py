"""Read and verify spatial reference images."""

import hashlib
import json

import torch
from safetensors.torch import load_file, save_file

from ..large.vision import compact, encode, load_encoder, unpack
from .model import project

DEV = ("release", "cool", "short")
SEEDS = (17, 71)


def read(path):
    return json.loads(path.read_text())


def sha(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


@torch.no_grad()
def views(root, rgb, device):
    path = root / "views.safetensors"
    key = torch.tensor(
        list(hashlib.sha256("".join(map(sha, rgb)).encode()).digest()),
        dtype=torch.uint8,
    )
    if path.exists():
        old = load_file(path)
        if not torch.equal(old["key"], key):
            raise ValueError("Stale view cache")
        return old["features"].to(device).float()
    encoder = load_encoder(device)
    z = torch.cat(
        [
            project(unpack(compact(encode(encoder, rgb[i : i + 8]))))
            for i in range(0, len(rgb), 8)
        ]
    )
    save_file({"features": z.cpu(), "key": key}, path)
    return z.float()
