"""Fuse indexing and conversion of long, immutable GPU feature rows."""

import torch
import triton
import triton.language as tl


@triton.jit
def _gather(features, ids, output, width: tl.constexpr, block: tl.constexpr):
    col = tl.program_id(0) * block + tl.arange(0, block)
    row = tl.program_id(1)
    # A full shard can contain more than 2^32 elements.
    index = tl.load(ids + row).to(tl.int64)
    x = tl.load(features + index * width + col)
    tl.store(output + row.to(tl.int64) * width + col, x)


def gather(features, ids):
    width = features.shape[1] * features.shape[2]
    block = 1024
    if width % block or ids.numel() > 65535:
        return features.index_select(0, ids).bfloat16()
    out = features.new_empty((len(ids), *features.shape[1:]), dtype=torch.bfloat16)
    _gather[width // block, len(ids)](features, ids, out, width, block)
    return out
