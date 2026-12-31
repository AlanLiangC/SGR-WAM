"""Per-command data support and FastWAM noise coordinates."""

import torch


def mix(u, length, sigma, eps):
    """Interpolate only witnessed controls. Never train on repeated/padded targets."""
    if (
        u.shape != eps.shape
        or u.shape[1:] != (32, 14)
        or sigma.shape not in ((len(u), 4), (len(u), 1))
    ):
        raise ValueError("Expected 32 14-D commands and one or four clocks per window")
    valid = torch.arange(32, device=u.device)[None] < length[:, None]
    # The fill has the stated noise level even in a short recovery window.
    # Exclude every such key from attention and all such targets from FM.
    last = u[torch.arange(len(u), device=u.device), length - 1]
    clean = torch.where(valid[..., None], u, last[:, None])
    tau = sigma.repeat_interleave(32 // sigma.shape[1], dim=1).unsqueeze(-1)
    noisy = torch.lerp(clean, eps, tau)
    return noisy.to(torch.bfloat16), tau, eps - clean, valid


def attention(mask, valid, future=None):
    """Intersect the first-frame causal mask with each example's real keys."""
    if mask.ndim != 2 or valid.shape[1] != 32 or mask.size(1) <= 32:
        raise ValueError("Invalid action attention shape")
    visual = mask.size(1) - 32
    if future is None:
        keys = torch.nn.functional.pad(valid, (visual, 0), value=True)
    else:
        if visual % 3 or future.shape != (len(valid), 2):
            raise ValueError("Expected one current and two future frames")
        frames = torch.nn.functional.pad(future, (1, 0), value=True)
        keys = torch.cat((frames.repeat_interleave(visual // 3, 1), valid), dim=1)
    return mask[None, None] & keys[:, None, None, :]


def error(velocity, target, valid):
    per_command = (velocity.float() - target).square().mean(-1)
    return per_command.masked_fill(~valid, 0).sum(1) / valid.sum(1).clamp_min(1)
