"""Re-sample action noise with one shared current image and language prefill."""

import numpy as np
import torch


@torch.inference_mode()
def sample(prior, rgb, q, step, n):
    """The first candidate is the unmodified released policy, with seed=step."""
    if n < 1 or n > 16 or step < 0 or step % 24:
        raise ValueError("Bad proposal request")
    model = prior.model
    base = model(rgb, q, prior.ctx, seed=step)
    if n == 1:
        return base[None, :24].astype(np.float32)
    # The policy server is single-threaded. The visual cache still belongs to
    # this request. Subsequent candidates update only the denoising inputs.
    extra = []
    for j in range(1, n):
        noise = torch.randn(
            1, 32, 14, generator=torch.Generator().manual_seed(step + 10007 * j)
        )
        x = noise.to(model.device, model.x.dtype)
        for i, delta in enumerate(model.dt):
            model.x.copy_(x)
            model.t.copy_(model.ts[i : i + 1])
            model.action_graph.replay()
            x = x + model.pred * delta
        extra.append(x)
    decoded = model.codec.decode(torch.cat(extra).float().cpu().numpy())
    return np.concatenate([base[None], decoded])[:, :24].astype(np.float32)
