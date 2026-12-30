"""Repeat the previous and spatial readouts without access to simulator task labels."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..feedback.field import load_anchor
from ..robotwin.scene import save
from ..robotwin.scene import sha as digest
from .evaluate import read, sha, views
from .generate import interpolate, predict, resources
from .spatial_decode import Decoder

MODES = ("matched", "spatial")


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/field"))
    p.add_argument("--spatial", type=Path, default=Path("runs/spatial"))
    p.add_argument("--previous", type=Path, default=Path("runs/generation"))
    args = p.parse_args()
    device = "cuda"
    root = args.root
    paths = sorted((root / "anchor").glob("*.json"))
    if len(paths) != 200:
        raise ValueError("Incomplete cohort")
    images = []
    inputs = []
    for path in paths:
        item, _ = load_anchor(root, path.stem, False)
        site = Path(item["scene"])
        scene = read(site / "scene.json")
        rgb = np.load(site / "rgb.npy")
        if (
            item["rgb"] != sha(rgb)
            or item["caption"] != digest(scene["instruction"].encode())
            or item["q"] != scene["initial"]["q"]
        ):
            raise ValueError("Wrong initial observation")
        images.append(rgb)
        inputs.append(item)
    features = views(root, images, device)
    old = read(args.previous / "calibration.json")
    cfg = read(args.spatial / "calibration.json")
    choice = cfg["chosen"]["grounded"]
    net = Decoder(args.spatial, device)
    meta, nets, norm, groups, _, controls, home = resources(args.previous, device)
    table = {t: controls(groups[t, 0])[1] for t in meta["tasks"]}
    q = home[None]
    support = torch.cat(list(table.values())).view(-1, 14) * norm["scale"] + home
    lo, hi = support.amin(0).minimum(home), support.amax(0).maximum(home)
    if cfg["runs"] != net.runs or not torch.equal(net.home, q):
        raise ValueError("Changed model or joints")
    for k in MODES:
        (root / "prefix" / k).mkdir(exist_ok=True, parents=True)
    logs = {}
    for i, (src, a) in enumerate(zip(paths, inputs, strict=True)):
        t = a["inferred"]
        x = features[i : i + 1]
        if a["q"] != sha(home.cpu().numpy()):
            raise ValueError("Not a home start")
        bank = table[t]
        _, s = predict(nets, x, q, norm["text"][meta["tasks"].index(t)], norm, bank)
        y = (s["attention"] / old["temperature"]["attention"]).softmax(-1) @ bank
        matched = interpolate(
            q, (q[:, None] + y.view(1, 6, 14) * norm["scale"]).clamp(lo, hi)
        )
        spatial = net.decode(
            t, net.features(t, x), "grounded", choice["tau"], choice["weight"]
        )
        logs[src.stem] = {"inferred": t, "caption": a["caption"], "rgb": a["rgb"]}
        for k, path in zip(MODES, (matched, spatial), strict=True):
            cmd = path[0].cpu().numpy()
            if cmd.shape != (48, 14) or not np.isfinite(cmd).all():
                raise ValueError(k)
            logs[src.stem][k] = sha(cmd)
            np.save(root / "prefix" / k / (src.stem + ".npy"), cmd)
    save(
        root / "confirmation.json",
        {
            "previous": old["temperature"]["attention"],
            "spatial": choice,
            "records": logs,
        },
    )
    print("Locked", len(logs), "pairs with the same inferred skills")


if __name__ == "__main__":
    main()
