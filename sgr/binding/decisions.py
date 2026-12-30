"""Prepare archived fork comparisons without using any post-decision observations."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from ..feedback.branch import pool
from ..large.vision import compact, encode, load_encoder, unpack
from .choice import Evidence, fit, score
from .evaluate import read, sha
from .model import project


def previous():
    source = Path("runs/generation")
    root = Path("runs/replan")
    with np.load(root / "decoder.npz") as decoder:
        for path in sorted((root / "frames").glob("*.npz")):
            stem = path.stem
            task, start = stem.split("-")
            p = source / "scenes/generation" / task / start
            initial = np.load(p / "rgb.npy")
            with np.load(p / "initial.npz") as arr:
                q0 = arr["q"]
            with np.load(path) as arr:
                images = [initial, arr["rgb"]]
                states = [q0, arr["q"]]
            opener = np.load(source / "prefix/attention" / (stem + ".npy"))
            choices = {"attention": opener}
            result = {}
            for tag in ("attention", "refresh", "held", "early", "stale"):
                r = source if tag == "attention" else root
                loc = r / "eval" / tag / stem
                raw = read(loc.with_suffix(".json"))
                result[tag] = int(raw["success"])
                actual = np.load(loc.with_suffix(".npy"))
                if tag in ("refresh", "held"):
                    key = "live" if tag == "refresh" else "held"
                    choices[tag] = np.concatenate(
                        [opener[:24], decoder[f"{stem}/{key}"]]
                    )
                elif tag != "attention":
                    choices[tag] = actual[:48]
                if not np.array_equal(choices[tag][: len(actual)], actual[:48]):
                    raise ValueError("Command mismatch")
            yield task, int(start), images, states, choices, result


def development(root):
    base = Path("runs/generalization/eval/release/clean/normal")
    scale = np.asarray(
        read(Path("cache/rt50/index.json"))["stats"]["q_std"], np.float32
    )
    for orig in sorted(base.glob("*.json")):
        src = root / "eval/pool" / orig.name
        row = read(src)
        ref = read(orig)
        if any(
            row[k] != ref[k]
            for k in ("initial", "instruction", "seed", "rgb", "limit", "task")
        ):
            raise ValueError("Reference changed")
        with np.load(src.with_suffix(".npz")) as arr:
            images = arr["rgb"][:2]
            q = arr["q"][[0, 3]]
            u, v = arr["proposals"][:2]
        if (
            sha(images[0]) != row["rgb"]
            or sha(images[1]) != row["events"][3]["input_rgb"]
        ):
            raise ValueError("Image mismatch")
        choices = {
            "release": np.vstack((u[0], v[0])),
            "pool": np.vstack((u[0], pool(v, scale))),
        }
        for tag, path in (("release", orig), ("pool", src)):
            cmd = np.load(path.with_suffix(".npy"))
            if not np.array_equal(cmd[:48], choices[tag][: len(cmd)]):
                raise ValueError(f"Candidate changed at {path}")
        yield (
            row["task"],
            row["start"],
            images,
            q,
            choices,
            {"release": int(ref["success"]), "pool": int(row["success"])},
        )


@torch.inference_mode()
def extract(root, subset):
    inputs = previous() if subset == "previous" else development(root)
    evidence = Evidence(Path("runs/generation"), "cuda")
    encoder = load_encoder("cuda")
    data = []
    for task, start, rgb, q, options, result in inputs:
        image = project(unpack(compact(encode(encoder, rgb)))).float()
        x = evidence.features(
            task, image, np.stack(q), np.stack(list(options.values()))
        )
        data.append(
            {
                "task": task,
                "start": start,
                "choices": list(options),
                "outcome": result,
                "features": {k: v.tolist() for k, v in x.items()},
            }
        )
    expected = 100 if subset == "previous" else 200
    if len(data) != expected:
        raise ValueError("Incomplete fork records")
    dst = root / (subset + ".json")
    dst.write_text(json.dumps(data, allow_nan=False) + "\n")
    print("Extracted", len(data), "forks")


def pairs(items, cols):
    samples = []
    for row in items:
        x = np.asarray([row["features"][k] for k in cols]).T
        labels = [row["outcome"][k] for k in row["choices"]]
        for i, j in combinations(range(len(x)), 2):
            samples.append((x[j] - x[i], labels[j] - labels[i]))
    return np.stack([x for x, y in samples]), np.array([y for x, y in samples])


def train(root):
    import hashlib

    from ..feedback import RELEASE, manifest_hash
    from ..robotwin.scene import save

    src = root / "previous.json"
    training = read(src)
    if len(training) != 100 or any(
        r["start"] not in (1280000, 1280100) for r in training
    ):
        raise ValueError("Expected the previous 100 training starts")
    cols = list(training[0]["features"])
    x, y = pairs(training, cols)
    model = fit(x, y, 20.0)
    model.update(
        format="sgr-choice-1",
        columns=cols,
        minimum_margin=0.4,
        release=RELEASE,
        pool_size=5,
        neighbors=3,
        intent=hashlib.sha256((root / "intent.safetensors").read_bytes()).hexdigest(),
        training=hashlib.sha256(src.read_bytes()).hexdigest(),
    )
    save(root / "ranker.json", model)
    print("Locked", manifest_hash(model))
    data = read(root / "development.json")
    m = {(v["task"], v["start"]): v for v in read(root / "intent.json")}
    dx, dy = pairs(data, cols)
    mask = np.array(
        [m[r["task"], r["start"]]["margin"] >= model["minimum_margin"] for r in data]
    )
    take = mask & (score(model, dx) > 0.0)
    print(
        "Development",
        take.sum(),
        "changed",
        sum(dy[take] == 1),
        "gains",
        sum(dy[take] == -1),
        "losses",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/branch"))
    parser.add_argument(
        "--subset", choices=("previous", "development", "train"), required=True
    )
    args = parser.parse_args()
    if args.subset == "train":
        train(args.root)
    else:
        extract(args.root, args.subset)


if __name__ == "__main__":
    main()
