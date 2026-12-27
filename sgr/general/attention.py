"""Compute the same multi-head attention with few queries and many fixed patches."""

import math

import torch
from torch.nn import functional as F


def standardize(net, tokens):
    # Cache only the fixed part of LayerNorm. Its two affine parameters stay trainable.
    norm = net.patch[0]
    return F.layer_norm(tokens.float(), norm.normalized_shape, eps=norm.eps)


def read_patches(net, normalized, query):
    """Associate Q (X W_K)^T as (Q W_K^T) X^T, and A (X W_V) as (A X) W_V.

    This keeps the expensive trainable projections on the few queries, not on
    every image location. The key bias is constant over the softmax dimension.
    """
    norm, patch = net.patch
    attn = net.read
    b, length, d = query.shape
    h, k = attn.num_heads, attn.head_dim
    wq, wk, wv = attn.in_proj_weight.chunk(3)
    bq, _, bv = attn.in_proj_bias.chunk(3)
    pos = net.position[0]
    # W @ (gamma * x + beta) + bias = P @ x + offset
    proj = patch.weight * norm.weight
    offset = patch(norm.bias)
    q = F.linear(query, wq, bq).view(b, length, h, k)
    keys = torch.einsum("bthk,hkd->bhtd", q, wk.view(h, k, d))
    keys = keys.reshape(b, h * length, d) * (1 / math.sqrt(k))
    visual = keys @ proj
    x = normalized.to(visual.dtype)
    scores = torch.bmm(visual, x.transpose(1, 2)) + keys @ pos.T
    weights = scores.softmax(dim=-1)
    pooled = torch.bmm(weights, x)
    values = F.linear(pooled, proj, offset) + weights @ pos
    result = torch.einsum(
        "bhtd,hkd->bthk", values.view(b, h, length, d), wv.view(h, k, d)
    )
    return attn.out_proj(result.reshape(b, length, d) + bv)
