"""Instruction cache. No model downloads, task tables or prompt-dependent control rules."""

import os
from pathlib import Path

import torch
import torch.nn.functional as F

DEFAULT_TEXT = (
    Path(__file__).resolve().parents[4] / "pure_checkpoints/Qwen/Qwen3-Embedding-0.6B"
)


def text_root(path=None):
    return (
        Path(os.environ.get("SGR_TEXT_MODEL") or path or DEFAULT_TEXT)
        .expanduser()
        .resolve()
    )


@torch.inference_mode()
def embed(sentences, model_path=None, device="cpu", batch_size=16):
    from transformers import AutoModel, AutoTokenizer

    path = text_root(model_path)
    if not path.is_dir():
        raise FileNotFoundError(
            f"Set SGR_TEXT_MODEL to local Qwen3-Embedding-0.6B weights. Missing {path}"
        )
    if not sentences:
        raise ValueError("No instructions to embed")
    tokenizer = AutoTokenizer.from_pretrained(
        path, padding_side="left", local_files_only=True
    )
    dtype = (
        torch.bfloat16
        if torch.device(device).type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float32
    )
    encoder = (
        AutoModel.from_pretrained(path, dtype=dtype, local_files_only=True)
        .to(device)
        .eval()
    )
    blocks = []
    for j in range(0, len(sentences), batch_size):
        tokens = tokenizer(
            sentences[j : j + batch_size],
            padding=True,
            return_tensors="pt",
            max_length=512,
            truncation=True,
        ).to(device)
        # Left padding puts the final non-padding token at the same index in each row.
        last = encoder(**tokens, use_cache=False).last_hidden_state[:, -1].float()
        blocks.append(F.normalize(last, dim=-1).cpu())
    return torch.cat(blocks).contiguous()
