"""Training-only matched controls. Never open blind scenes or held-out task labels here."""

import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch.nn import functional as F

from ..large.vision import load_encoder, compact, encode, unpack
from .contact import teacher_of


def pool(tokens):
    return (32 * F.normalize(tokens.float().sum(1), dim=1)).bfloat16()


def text_bank(cache, index, blocked):
    vectors = []
    from ..large.text import signature

    for path in sorted(cache.glob("text-*.safetensors")):
        with safe_open(path, framework="pt") as f:
            tokens = f.get_tensor("tokens")
            lo = int(f.metadata()["start"])
            if (
                lo != sum(map(len, vectors))
                or signature(index["sentences"][lo : lo + len(tokens)])
                != f.metadata()["digest"]
            ):
                raise ValueError("Caption cache mismatch")
            vectors.append(pool(tokens.cuda()))
    text = torch.cat(vectors)
    row = np.empty(index["n"], np.int64)
    alternatives = set()
    for e in index["episodes"]:
        row[e["start"] : e["start"] + e["n"]] = e["text"][0]
        if e["task"] == "grab_roller":
            alternatives.update(e["text"])
    # The controlled pilot has a single object/goal and no choice of arm.
    ids = [
        i
        for i in sorted(alternatives)
        if " ".join(index["sentences"][i].split()) not in blocked
    ]
    return text, torch.from_numpy(row).cuda(), text[ids]


def quantize(z):
    return unpack(compact(z.cuda()))


def tensors(rows):
    return {k: torch.stack([v[k] for v in rows]).cuda() for k in rows[0]}


def continuation_rows(rgb, q, u, limit):
    """Use actual successful approaches and hand control back at the observed re-close."""
    jaws = u[:, 6::7]
    closing = np.where(np.diff(jaws, axis=0).min(axis=1) < -0.01)[0]
    boundary = min(int(closing[0]) + 1 if len(closing) else len(u), limit)
    for t in range(8, min(len(u), boundary + 16), 8):
        yield dict(
            z=rgb[t // 8],
            origin=q[0],
            q=q[t // 4],
            u=u[np.minimum(t + np.arange(24), len(u) - 1)],
            keep=torch.tensor(t < boundary),
        )


def prepare(cache, root, mode, holdout, limit=0, manifest=None):
    src = cache / "native.safetensors"
    with safe_open(src, framework="pt") as f:
        prompts = json.loads(f.metadata()["prompts"])
    bank = load_file(src)
    rows = bank["rows"]
    names = []
    development = []
    examples = []
    checks = []
    ordinary = []
    continuations = []
    for pos, neg in bank["pairs"]:
        if not (
            rows[neg, 355] == 1
            and rows[neg, 350] >= 24
            and rows[pos, 351] == 2
            and rows[neg, 351] == 1
            and torch.equal(rows[pos, :14], rows[neg, :14])
        ):
            raise ValueError("Invalid pilot pair")
        text = pool(bank["tokens"][int(rows[neg, 353])][None])[0]
        examples.append(
            dict(
                z=bank["latents"][[pos.item(), neg.item()]],
                q=rows[neg, :14],
                u=rows[neg, 14:350].reshape(24, 14),
                text=text,
            )
        )
        names.append(f"pilot/{pos.item()}")
    model = load_encoder("cuda")

    def features(frames):
        return encode(model, frames).cpu()

    for path in sorted(
        Path("runs/rt/scenes/test/grab_roller").glob("*/matched/probe.json")
    ):
        if not json.loads(path.read_text())["eligible"]:
            raise ValueError("Not a valid pilot control")
        prompt = " ".join(
            json.loads((path.parent.parent / "expert.json").read_text())[
                "instruction"
            ].split()
        )
        text = pool(bank["tokens"][prompts.index(prompt)][None])[0]
        pair = []
        for name in ("normal", "miss"):
            with np.load(path.parent / (name + ".npz")) as d:
                pair.append(d["rgb"])
                q = d["q"]
        checks.append(dict(z=features(pair), q=torch.from_numpy(q), text=text))
    if len(checks) != 3:
        raise ValueError("Missing development scenes")
    if mode == "visual":
        for split in ("train", "dev"):
            for folder in ["contacts", "high", "late"]:
                for p in sorted((root / folder / split).glob("*/*/pair.json")):
                    if p.parent.parent.name == holdout:
                        continue
                    refined = p.with_name("refined.json")
                    if manifest is not None:
                        if (
                            split == "train"
                            and str(refined.relative_to(root)) in manifest[split]
                        ):
                            p = refined
                        if str(p.relative_to(root)) not in manifest[split]:
                            continue
                    elif split == "train" and refined.is_file():
                        p = refined
                    d = json.loads(p.read_text())
                    name = teacher_of(d)
                    if not name:
                        continue
                    if (
                        not d["paired"]
                        or d["cases"]["miss_continue"]["success"]
                        or d["miss"]["q"] != d["normal"]["q"]
                    ):
                        raise ValueError(p)
                    case = d["cases"][name]
                    if not (
                        case["success"]
                        and case["initial_sha256"]
                        == d["cases"]["miss_continue"]["initial_sha256"]
                    ):
                        raise ValueError(p)
                    with (
                        np.load(p.parent / "snapshots.npz") as snap,
                        np.load(p.parent / (name + ".npz")) as traj,
                    ):
                        if (
                            not np.array_equal(snap["q"], traj["q"][0])
                            or len(traj["action"]) < 24
                        ):
                            raise ValueError(p)
                        z = features([snap["normal_rgb"], snap["miss_rgb"]])
                        q = torch.from_numpy(snap["q"]).float()
                        text = torch.zeros_like(examples[0]["text"])
                        if split == "dev":
                            development.append(str(p.relative_to(root)))
                            checks.append(dict(z=z, q=q, text=text))
                            continue
                        action = torch.from_numpy(traj["action"][:24]).float()
                        examples.append(dict(z=z, q=q, u=action, text=text))
                        names.append(str(p.relative_to(root)))
                        # Same physical fork at the compressed demonstration resolution.
                        with np.load(p.parent / "normal_continue.npz") as normal:
                            pair = features([normal["rgb"][0], traj["rgb"][0]])
                            examples.append(dict(z=pair, q=q, u=action, text=text))
                        ordinary.append(features(traj["rgb"][2:6:2]))
                        if limit:
                            rgb = features(traj["rgb"][: (limit + 16) // 4 : 2])
                            continuations.extend(
                                continuation_rows(
                                    rgb,
                                    torch.from_numpy(traj["q"]).float(),
                                    torch.from_numpy(traj["action"]).float(),
                                    limit,
                                )
                            )
    if manifest is not None and manifest != {"train": names, "dev": development}:
        raise ValueError("Recovery manifest and verified scenes differ")
    model = None
    torch.cuda.empty_cache()
    train, dev = tensors(examples), tensors(checks)
    for data in [train, dev]:
        data["z"] = quantize(data["z"])
    valid = bank["latents"][rows[:, 354] == 2]
    ordinary = torch.cat([bank["latents"][bank["pairs"][:, 1] + 2], *ordinary])
    extra = tensors(continuations) if continuations else None
    if extra is not None:
        extra["z"] = quantize(extra["z"])
    return train, dev, quantize(valid), quantize(ordinary), names, set(prompts), extra
