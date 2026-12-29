"""Free-running pointer and rolling buffer on native validation recordings, plus measured resets."""

import torch

from ..flow import RollingBuffer
from .vision import unpack


@torch.inference_mode()
def measure(net, bank, *, seed=1103, noise_scale=0.25):
    net.eval()
    device = bank.rows.device

    def rollout():
        return RollingBuffer(
            net, torch.Generator(device=device).manual_seed(seed), noise_scale
        )

    def error(ids, out):
        row = bank.rows[ids]
        u = net.normalize(row[:, :14], row[:, 14:350].reshape(-1, 24, 14))[:, :8]
        mask = torch.arange(8, device=device)[None] < row[:, 350:351]
        return ((u - out).abs().mean(-1) * mask).sum(1) / mask.sum(1).clamp_min(1)

    def step(ids, k, flow):
        row = bank.rows[ids]
        goals = net.instruction(bank.tokens[row[:, 353].long()]).goals
        ix = torch.arange(len(ids), device=device)
        g = goals[ix, k]
        z = net.bottleneck(unpack(bank.latents[ids]), g)
        p = net.progress(z, g).sigmoid()
        k = (k + (p > net.cfg.threshold)).clamp_max(net.cfg.slots - 1)
        q = row[:, :14]
        output = flow.update(net.context(z, goals[ix, k], q, p), q)
        return k, p, error(ids, output)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        ids = bank.val[bank.rows[bank.val, 354] == 2]
        ends = ids[bank.rows[ids, 356] == 0]
        if len(ends) != 12:
            raise ValueError("Expected 12 complete validation recordings")
        starts = torch.cat([ids[:1], ends[:-1] + 1])
        flow = rollout()
        k = torch.zeros_like(starts)
        losses = []
        for t in range(int((ends - starts).max()) + 1):
            pos = starts + t
            k, _, err = step(torch.minimum(pos, ends), k, flow)
            losses.append(err[pos <= ends])
        demo = torch.cat(losses).mean()
        ids = bank.val[bank.rows[bank.val, 354] == 3]
        _, p, err = step(ids, torch.ones_like(ids), rollout())
        row = bank.rows[ids]
        retry = err[row[:, 355].bool()].mean()
        pos, neg = row[:, 351] == 2, row[:, 351] == 1
        balanced_brier = 0.5 * ((1 - p[pos]).square().mean() + p[neg].square().mean())
        metrics = dict(
            demo_l1=float(demo),
            retry_l1=float(retry),
            gate_recall=float((p[pos] > net.cfg.threshold).float().mean()),
            specificity=float((p[neg] <= net.cfg.threshold).float().mean()),
            brier=float(balanced_brier),
            score=float(demo + 0.2 * retry + 0.1 * balanced_brier),
        )
    net.train()
    return metrics
