"""Build a compact frozen-feature cache and refit the original two-logit head."""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from .motor import ROOT
from .train import Examples, dataset, fit, metrics
from .world import OutcomeModel

RESNET = ROOT / "checkpoints/torch/hub/checkpoints/resnet18-f37072fd.pth"
COLUMNS = ("q", "action", "label", "held", "group", "source", "ids")


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cache_key():
    return np.array(
        [
            digest(file)
            for file in (
                RESNET,
                Path(__file__).with_name("world.py"),
                Path(__file__).with_name("train.py"),
            )
        ]
    )


@torch.inference_mode()
def build(file, net):
    samples = dataset(Path("cache/demos.npz"), Path("runs/trials"), Path("runs/reopen"))
    for name, count in (("demo", 100), ("sim", 720)):
        np.testing.assert_array_equal(samples.ids[samples.source == name], np.arange(count))
    x = torch.cat([net.encode(b) for b in torch.from_numpy(samples.rgb).split(64)]).numpy()
    file.parent.mkdir(exist_ok=True, parents=True)
    tmp = file.with_suffix(".tmp.npz")
    np.savez(tmp, x=x, signature=cache_key(), **{c: getattr(samples, c) for c in COLUMNS})
    tmp.replace(file)


def load(file):
    with np.load(file, allow_pickle=False) as d:
        if not np.array_equal(d["signature"], cache_key()):
            raise ValueError("Feature extractor or label code changed. Rebuild with --build.")
        data = Examples(rgb=None, **{k: d[k] for k in COLUMNS})
        x = torch.from_numpy(d["x"])
    if x.shape != (820, 1024) or not torch.isfinite(x).all():
        raise ValueError(f"Invalid feature cache {file}")
    return data, x


def refit(args):
    torch.set_num_threads(2)
    torch.manual_seed(0)
    if args.out.resolve() in {
        p.resolve() for p in (Path("checkpoints/coin"), Path("checkpoints/collector"))
    }:
        raise ValueError("Choose a new output directory to preserve the reference weights.")
    net = OutcomeModel().initialize(RESNET)
    if args.build or not args.cache.is_file():
        build(args.cache, net)
    samples, features = load(args.cache)
    choose = ~samples.validation
    if args.delay_only:
        choose &= (samples.source == "demo") | (samples.ids < 336)
    start = time.perf_counter()
    head = fit(features, samples, choose, args.steps)
    seconds = time.perf_counter() - start
    net.readout.load_state_dict(head.state_dict())
    with torch.inference_mode():
        pred = head(features).sigmoid().numpy()
    info = dict(
        cache_sha256=digest(args.cache),
        steps=args.steps,
        fit_seconds=seconds,
        train=int(choose.sum()),
        delay_only=args.delay_only,
        metrics=metrics(pred, samples),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    save_file(net.state_dict(), args.out / "world.safetensors")
    for name in ("actor.json", "actor.safetensors"):
        shutil.copyfile(Path("checkpoints/coin") / name, args.out / name)
    (args.out / "refit.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print(json.dumps(info, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--build", action="store_true", help="Rebuild when RGB examples or their labels change"
    )
    p.add_argument("--cache", type=Path, default=Path("cache/features.npz"))
    p.add_argument("--out", type=Path, default=Path("checkpoints/iteration"))
    p.add_argument("--steps", type=int, default=300)
    p.add_argument(
        "--delay-only", action="store_true", help="Omit the added temporary reopening trials in training"
    )
    args = p.parse_args()
    if args.steps < 1:
        p.error("steps must be positive")
    refit(args)


if __name__ == "__main__":
    main()
