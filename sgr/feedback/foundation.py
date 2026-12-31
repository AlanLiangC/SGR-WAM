"""Look up or encode the policy instruction using the frozen T5."""

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import torch
from nomoswam.config import PROMPT
from nomoswam.data.samples import context
from nomoswam.models.prepare import encode, encoder
from nomoswam.semantic.rt_wam import SHA, WEIGHTS

from . import RELEASE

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
