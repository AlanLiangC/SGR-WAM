"""Use frozen T5 tokens from the action prior for both planning and contact decisions."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch.nn import functional as F


def pooled(text):
    weight = text.ne(0).any(-1).float()
    mean = text.float().sum(-2) / weight.sum(-1, keepdim=True).clamp_min(1)
    return F.layer_norm(mean, (text.size(-1),))


def main():
    from nomoswam.config import PROMPT
    from nomoswam.data.samples import context
    from safetensors.torch import save_file

    from .scenes import read

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, default=Path("cache/rt50/index.json"))
    p.add_argument(
        "--out", type=Path, default=Path("cache/generalization/language.safetensors")
    )
    a = p.parse_args()
    torch.set_num_threads(1)
    sentences = read(a.index)["sentences"]

    def compute(text):
        x = context("robotwin", PROMPT.format(task=text))
        if x.shape != (128, 4096) or not torch.isfinite(x).all():
            raise ValueError("Corrupt T5 input")
        return pooled(x).to(torch.bfloat16)

    with ThreadPoolExecutor(12) as pool:
        vals = []
        for i, v in enumerate(pool.map(compute, sentences)):
            vals.append(v)
            if i % 5000 == 0:
                print("Pooled", i, len(sentences), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".tmp")
    save_file(
        {"language": torch.stack(vals)},
        tmp,
        metadata={"index": hashlib.sha256(a.index.read_bytes()).hexdigest()},
    )
    tmp.replace(a.out)
    print("Ready", len(vals), flush=True)


if __name__ == "__main__":
    main()
