"""Blockwise flow time for the 32-command absolute-action expert."""

import torch

BLOCKS, PERIOD = 4, 8
LENGTH = BLOCKS * PERIOD


def clock(tick, sub, steps):
    """FastWAM time decreases from sigma=1 (noise) to sigma=0 (clean)."""
    if steps < 1:
        raise ValueError("Expected at least one Euler substep")
    slot = torch.arange(BLOCKS, device=tick.device)
    level = tick[:, None].clamp(max=BLOCKS - 1) - slot
    active = level >= 0
    elapsed = (steps * level + sub[:, None]).clamp(min=0).float()
    return 1 - elapsed / (steps * BLOCKS), active


def sample_times(x, steps):
    # Choose from the exact inference clocks. Oversample the recurrent state.
    stage = torch.randint(4 * BLOCKS, (len(x),), device=x.device)
    sub = torch.randint(steps, (len(x),), device=x.device)
    return clock(stage, sub, steps)


def ticks(cold, steps):
    for i in range(0 if cold else BLOCKS - 1, BLOCKS):
        for j in range(steps):
            yield i, j


def expand(x):
    return x.repeat_interleave(PERIOD, 1).unsqueeze(-1)


def advance(x, v, active, steps):
    """Only live slots evolve. Each lives through exactly BLOCKS * steps updates."""
    return torch.where(expand(active), x - v.float() / (steps * BLOCKS), x)


def shift(x, noise):
    if x is None:
        if noise.shape[1] != LENGTH:
            raise ValueError("Incorrect bootstrap length")
        return noise
    if noise.shape[1] != PERIOD:
        raise ValueError("Incorrect noise tail")
    # The release normalizes absolute commands. No q-dependent rebasing.
    return torch.cat([x[:, PERIOD:], noise], dim=1)


def velocity(net, cache, x, sigma, residual=None):
    """Supply per-command AdaLN clocks while keeping the released attention mask."""
    ctx, mask, k, v, attn = cache
    if sigma.shape != (len(x), BLOCKS) or x.shape[1] != LENGTH:
        raise ValueError("The release requires four blocks of eight commands")
    t = (sigma.flatten() * 1000).to(x.dtype)
    tokens, _, mod, text, cm, freqs = net.action_expert.prepare(x, t, ctx, mask)
    if residual is not None:
        tokens = tokens + residual.to(tokens.dtype)
    mod = mod.unflatten(0, (len(x), BLOCKS)).repeat_interleave(PERIOD, 1)
    out = net.mot.forward_action_with_video_cache_tensor(
        action_tokens=tokens,
        action_freqs=freqs,
        action_t_mod=mod,
        action_context=text,
        action_context_mask=cm,
        video_cache_k=k,
        video_cache_v=v,
        action_attention_mask=attn,
    )
    return net.action_expert.post(out)
