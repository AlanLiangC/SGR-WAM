"""Bind the language, first image and starting joints to a demonstration posterior."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from ..binding.data import split
from ..binding.generate import interpolate
from ..binding.model import project
from ..binding.spatial_decode import Decoder
from ..large.vision import compact, encode, load_encoder, unpack
from ..robotwin.scene import save, sha
from . import manifest_hash
from .intent import Intent, read


class Anchor:
    def __init__(self, spatial, branch, device="cuda"):
        self.model = Decoder(spatial, device)
        cfg = read(spatial / "calibration.json")
        self.cfg = cfg["chosen"]["grounded"]
        self.intent = Intent(branch / "intent.safetensors")
        if cfg["runs"] != self.model.runs:
            raise ValueError("Different spatial weights")
        self.signature = manifest_hash(
            {
                "models": cfg["runs"],
                "readout": self.cfg,
                "intent": hashlib.sha256(
                    (branch / "intent.safetensors").read_bytes()
                ).hexdigest(),
            }
        )
        meta = self.model.meta
        self.entries = {}
        groups, _, _ = split(meta)
        for t in meta["tasks"]:
            eps = [e for e in meta["episodes"] if e["task"] == t and e["id"] % 20 != 19]
            first = [e["start"] for e in eps]
            if first != groups[t, 0]:
                raise ValueError("Training order changed")
            offsets = torch.arange(1, 13, device=device)
            idx = torch.tensor(first, device=device)[:, None] + offsets
            end = torch.tensor([e["start"] + e["n"] - 1 for e in eps], device=device)
            self.entries[t] = self.model.q[torch.minimum(idx, end[:, None])]

    @torch.inference_mode()
    def __call__(self, ctx, z, q):
        if not np.array_equal(self.model.home[0].cpu().numpy(), q):
            raise ValueError("Expected a zero-history input")
        intent, margin = self.intent(ctx, z)
        x = project(unpack(compact(z))).float()
        scores = self.model.features(intent, x)
        logits = (
            scores["goal"] / self.cfg["tau"] + self.cfg["weight"] * scores["location"]
        )
        w = logits.softmax(-1)
        table = self.entries[intent]
        # Condition on a single manipulation mode when two action modes disagree.
        pivot = table[logits.argmax()]
        delta = table - pivot
        wrapped = torch.atan2(delta.sin(), delta.cos())
        span = wrapped[:, 3:8].square().mean(1).sum(1)
        adjust = span / span.kthvalue(16).values.clamp_min(0.03)
        posterior = (logits - 0.5 * adjust).softmax(-1)
        goals = pivot + torch.einsum("bn,ntj->btj", posterior, wrapped)
        u = interpolate(self.model.home, goals)[0].cpu().numpy()
        return {
            "inferred": intent,
            "confidence": margin,
            "signature": self.signature,
            "effective": float(1 / (w @ w.T)),
            "support": float(1 / (posterior @ posterior.T)),
        }, u


def sources(root, development):
    if development:
        for f in sorted(
            Path("runs/generalization/scenes/clean").glob("*/*/scene.json")
        ):
            yield (
                f,
                Path("runs/binding/cross")
                / f.parents[1].name
                / f.parent.name
                / "rgb.npy",
            )
        for f in sorted(
            Path("runs/generation/scenes/generation").glob("*/*/scene.json")
        ):
            yield f, f.with_name("rgb.npy")
        root = Path("runs/branch")
    for f in sorted((root / "scenes/branch").glob("*/*/scene.json")):
        yield f, f.with_name("rgb.npy")


def main():
    from .foundation import Text

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/field"))
    p.add_argument("--spatial", type=Path, default=Path("runs/spatial"))
    p.add_argument("--branch", type=Path, default=Path("runs/branch"))
    p.add_argument("--dev", action="store_true")
    args = p.parse_args()
    encoder = load_encoder("cuda")
    text = Text()
    anchor = Anchor(args.spatial, args.branch)
    paths = list(sources(args.root, args.dev))
    if len(paths) != (500 if args.dev else 200):
        raise ValueError("Incomplete cohort")
    out = args.root / ("dev_anchor" if args.dev else "anchor")
    out.mkdir(exist_ok=True, parents=True)
    for i in range(0, len(paths), 8):
        part = paths[i : i + 8]
        images = [np.load(v) for _, v in part]
        latent = encode(encoder, images)
        for (file, _), rgb, z in zip(part, images, latent, strict=True):
            ref = read(file)
            ctx = text(ref["instruction"])
            with np.load(file.with_name("initial.npz")) as data:
                q = data["q"]
            if ref["rgb"] != sha(rgb.tobytes()) or ref["initial"]["q"] != sha(
                q.tobytes()
            ):
                raise ValueError("Scene inputs changed")
            item, u = anchor(ctx, z[None], q)
            key = file.parents[1].name + "-" + file.parent.name
            item.update(
                scene=str(file.parent),
                rgb=ref["rgb"],
                q=ref["initial"]["q"],
                caption=sha(ref["instruction"].encode()),
                proposal=sha(u.tobytes()),
            )
            np.save(out / (key + ".npy"), u)
            save(out / (key + ".json"), item)
        if not i % 80:
            print("Observed", i + len(part), len(paths), flush=True)
    print("Locked", anchor.signature)


if __name__ == "__main__":
    main()
