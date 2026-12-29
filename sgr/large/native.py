"""Build an isolated recovery bank and an independent panel of live expert views."""

import argparse
from pathlib import Path
import json
import numpy as np
import torch
from safetensors.torch import save_file
from ..language import embed
from ..robotwin.reset_data import contacts, resets
from .prepare import windows
from .vision import encode, load_encoder


def build(dest, pilot, source):
    meta = json.loads((source / "semantic.json").read_text())
    text = {}
    images = []
    groups = []
    pairs = []
    retry = []
    physical = []
    offset = 0

    def add(rgb, q, action, phase, sentence, teach, kind, valid, delta):
        nonlocal offset
        ts = text.setdefault(" ".join(sentence.split()), len(text))
        n = len(q)
        ids = np.arange(offset, offset + n)
        images.append(rgb)
        nxt = np.minimum(ids + delta, ids[-1])
        ready = ids + delta <= ids[-1]
        info = np.column_stack(
            [
                q,
                action.reshape(n, -1),
                valid,
                phase,
                nxt,
                np.full(n, ts),
                np.full(n, kind),
                teach,
                ready,
            ]
        )
        groups.append(info)
        offset += n
        return ids

    def branch(data, kind):
        rgb, q, a, info = data
        phase = info[:, 1]
        ts = meta["sentences"][int(info[0, 0])]
        length = info[:, 5]
        return add(rgb, q, a, phase, ts, info[:, 3], kind, length, 2)

    for split in ("train", "val"):
        for row, *data in resets(pilot / "dense", meta, split, lengths=True):
            ids = branch(data, 1 if split == "train" else 3)
            if split == "train":
                physical.extend(ids)
                if row["teacher"]:
                    retry.extend(ids[:-1][:5])
    for _, normal, failed, fix in contacts(pilot / "dense", meta, lengths=True):
        pos = branch(normal, 1)
        neg = branch(failed, 1)
        correct = branch(fix, 1)
        pairs.append((pos[0], correct[0]))
        physical.extend([*pos, *neg, *correct])
        retry.extend(correct[:-1][:5])
    # Native validation trajectories are outside the release and outside the reset training set.
    paths = sorted((pilot / "scenes/test").glob("*/*/expert.json")) + sorted(
        (pilot / "dense/val").glob("*/*/expert.json")
    )
    if len(paths) != 12 or len(pairs) != 5 or not len(retry):
        raise ValueError("Incomplete native training or validation sources")
    for path in paths:
        ep = json.loads(path.read_text())
        if not ep["expert_success"]:
            raise ValueError("Invalid validation control")
        with np.load(path.with_suffix(".npz")) as z:
            q, a, valid, phase = windows(z["q"], z["action"])
            phase[z["dz"][::8].max(1) >= 0.02] = 2
            add(
                z["rgb"][::8],
                q,
                a,
                phase,
                ep["instruction"],
                np.ones(len(q)),
                2,
                valid,
                1,
            )
    encoder = load_encoder("cuda")
    rgb = np.concatenate(images)
    latents = torch.cat(
        [encode(encoder, b).cpu() for b in np.array_split(rgb, (len(rgb) + 7) // 8)]
    )
    del encoder
    torch.cuda.empty_cache()
    tokens = embed(list(text), device="cuda", batch_size=16).bfloat16()
    if not torch.isfinite(latents).all() or not torch.isfinite(tokens).all():
        raise ValueError("Invalid native embedding")
    data = dict(
        tokens=tokens,
        latents=latents,
        rows=torch.from_numpy(np.concatenate(groups)).float(),
        pairs=torch.tensor(pairs),
        physical=torch.tensor(physical),
        retry=torch.tensor(retry),
    )
    tmp = dest / "native.partial"
    save_file(data, tmp, metadata=dict(prompts=json.dumps(list(text))))
    tmp.replace(dest / "native.safetensors")
    print(
        "Native",
        len(latents),
        "observations",
        len(pairs),
        "paired controls",
        len(retry),
        "retry windows",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path("cache/rt50"))
    p.add_argument("--pilot", type=Path, default=Path("runs/rt"))
    p.add_argument("--source", type=Path, default=Path("cache/robotwin_joint"))
    args = p.parse_args()
    build(args.base, args.pilot, args.source)
