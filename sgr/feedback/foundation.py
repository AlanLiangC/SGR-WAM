"""Released three-view FastWAM as a frozen action prior. No task or scene labels."""

import argparse
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from nomoswam.config import PROMPT
from nomoswam.data.samples import context
from nomoswam.models.prepare import encode, encoder
from nomoswam.semantic.rt_wam import REPLAN, SHA, WEIGHTS, Deployment, verify_files

from . import RELEASE
from .contact import commit_length

BASE = SHA[WEIGHTS]
if BASE != RELEASE:
    raise ValueError("Unexpected FastWAM release")
CACHE = Path("cache/feedback/t5")


class Text:
    def __init__(self):
        self.t5 = None
        self.device = os.environ.get("SGR_T5_DEVICE", "cuda")
        self._cached = lru_cache(maxsize=32)(self._load)

    def __call__(self, sentence):
        return self._cached(sentence)

    @torch.inference_mode()
    def _load(self, sentence):
        prompt = PROMPT.format(task=sentence)
        try:
            return context("robotwin", prompt)
        except FileNotFoundError:
            pass
        key = hashlib.sha256(prompt.encode()).hexdigest()
        destination = CACHE / f"{key}.pt"
        if destination.is_file():
            return torch.load(destination, map_location="cpu", weights_only=True)
        if self.t5 is None:
            from transformers.modeling_utils import no_init_weights

            with no_init_weights():
                self.t5 = encoder(self.device)
        payload = encode(prompt, self.t5, self.device)
        x = payload["context"].masked_fill(~payload["mask"][:, None], 0)
        if x.shape != (128, 4096) or not torch.isfinite(x).all():
            raise ValueError("Invalid T5 embedding")
        destination.parent.mkdir(parents=True, exist_ok=True)
        tmp = destination.with_suffix(f".{os.getpid()}.tmp")
        torch.save(x, tmp)
        tmp.replace(destination)
        return x


class Prior:
    """Preserve the release's 32-command, 10-iteration proposal and 24-command stride."""

    def __init__(self, shared=None, *, sampling=None):
        self.model = Deployment("cuda") if shared is None else shared.model
        self.text = Text() if shared is None else shared.text
        cfg = sampling or {}
        self.temperature = cfg.get("temperature", 1.0)
        self.stride = cfg.get("stride", REPLAN)
        self.refresh = cfg.get("refresh", False)
        if shared is None:
            torch.cuda.empty_cache()

    def reset(self, prompt):
        self.ctx = self.text(prompt)
        self.pending = None

    def discard(self):
        self.pending = None

    @torch.inference_mode()
    def next(self, rgb, q, step):
        fresh = self.pending is None
        if fresh:
            if self.temperature == 1.0:
                chunk = self.model(rgb, q, self.ctx, seed=step)
            else:
                from .rolling import encode_image

                z = encode_image(self.model.net, rgb)
                state = torch.as_tensor(
                    self.model.codec.normalize(q), device=z.device, dtype=z.dtype
                )[None]
                text = self.ctx.to(z.device, z.dtype)[None]
                noise = (
                    torch.randn(
                        1, 32, 14, generator=torch.Generator().manual_seed(step)
                    )
                    * self.temperature
                )
                x = self.model.denoise(
                    z[:, :, None], state, text, noise.to(z.device, z.dtype)
                )
                chunk = self.model.codec.decode(x[0].float().cpu().numpy())
            self.pending = chunk[: commit_length(q, chunk, self.stride, self.refresh)]
        actions = np.ascontiguousarray(self.pending[:8], dtype=np.float32)
        self.pending = self.pending[8:] if len(self.pending) > 8 else None
        return actions, fresh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--split", nargs="+", default=["train"])
    parser.add_argument("--root", type=Path, default=Path("runs/feedback"))
    args = parser.parse_args()
    if args.verify:
        verify_files()
        print("Verified official release", BASE)
    paths = [
        p
        for split in args.split
        for p in (args.root / "scenes" / split).glob("*/*/scene.json")
    ]
    if args.smoke:
        paths += sorted(Path("runs/rt50/eval/final/epoch-0057").glob("*.json"))
    text = Text()
    for i, path in enumerate(paths):
        row = json.loads(path.read_text())
        x = text(row["instruction"])
        if i % 50 == 0:
            print(i, path, x.shape, x.abs().mean().item(), flush=True)
    print(f"Encoded {len(paths)} prompts.")
    text.t5 = None
    text._cached.cache_clear()
    del text
    torch.cuda.empty_cache()
    if args.smoke:
        prior = Prior()
        prior.reset(row["instruction"])
        frames = np.zeros((3, 240, 320, 3), dtype=np.uint8)
        q = np.zeros(14, dtype=np.float32)
        q[6::7] = 1
        base = prior.model(frames, q, prior.ctx, 0)
        got = np.vstack([prior.next(frames, q, i * 8)[0] for i in range(3)])
        np.testing.assert_array_equal(got, base[:24])
        print(
            "Prior parity",
            float(got.std()),
            torch.cuda.max_memory_allocated() // 2**20,
            "MiB",
        )


if __name__ == "__main__":
    main()
