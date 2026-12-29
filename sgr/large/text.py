"""Precompute two natural language prompts per trajectory with the local frozen Qwen."""

import json
import os
import hashlib
import sys
from pathlib import Path
from safetensors.torch import save_file
from safetensors import safe_open


def signature(sentences):
    return hashlib.sha256(
        json.dumps(sentences, ensure_ascii=False).encode()
    ).hexdigest()


def main():
    from ..language import embed
    import torch

    rank = int(os.getenv("LOCAL_RANK", "0"))
    world = int(os.getenv("WORLD_SIZE", "1"))
    torch.cuda.set_device(rank)
    root = Path(sys.argv[1])
    texts = json.loads((root / "index.json").read_text())["sentences"]
    start = rank * len(texts) // world
    block = texts[start : (rank + 1) * len(texts) // world]
    file = root / f"text-{rank:02}.safetensors"
    meta = dict(start=str(start), digest=signature(block))
    if file.exists():
        with safe_open(file, framework="pt") as f:
            if f.metadata() == meta:
                return
    tokens = embed(block, device=f"cuda:{rank}", batch_size=96).bfloat16()
    if not torch.isfinite(tokens).all() or not tokens.abs().sum((1, 2)).all():
        raise ValueError("Invalid text embeddings")
    tmp = file.with_suffix(".tmp")
    save_file({"tokens": tokens}, tmp, metadata=meta)
    tmp.replace(file)
    print("Text", rank, start, len(block), flush=True)


if __name__ == "__main__":
    main()
