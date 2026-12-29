"""Deterministic checkpoint selection on held-out demonstrations and physical resets."""

import numpy as np
import torch

from .data import demo_rows, resets
from .flow import RollingBuffer


class Validation:
    @torch.no_grad()
    def __init__(self, net, args, meta, tokens):
        self.lift_only = args.lift_only
        self.tokens = tokens.to(net.mean.device)
        examples = []
        for e in meta["episodes"]:
            if e["split"] != "val":
                continue
            rgb, q, a, info = demo_rows(args.base, e)
            ids = np.arange(0, len(q), 12)
            examples.append((rgb[ids], q[ids], a[ids], info[ids]))
        for item, rgb, q, a, info in resets(args.resets, meta, "val"):
            # RoboTwin's measured lift can occur on the last control step.
            end = len(q) if meta.get("benchmark") == "robotwin2" else 1
            examples.append((rgb[:end], q[:end], a[:end], info[:end]))
        rgb, self.q, self.action, self.info = [
            torch.as_tensor(np.concatenate(x), device=net.mean.device)
            for x in zip(*examples, strict=True)
        ]
        self.patches = torch.cat([net.visual_tokens(rows) for rows in rgb.split(128)])

    @torch.no_grad()
    def measure(self, net):
        net.eval()
        goals = net.instruction(self.tokens).goals
        text, phase, _, teach, physical = self.info.long().unbind(1)
        k = torch.where(physical.bool(), 1, phase)
        g = goals[text, k]
        z = net.bottleneck(self.patches, g)
        p = net.progress(z, g).sigmoid()
        g = goals[
            text, (k + (p > net.cfg.threshold).long()).clamp_max(net.cfg.slots - 1)
        ]
        ctx = net.context(z, g, self.q, p)
        gen = torch.Generator(device=g.device).manual_seed(1103)
        predicted = RollingBuffer(net, gen, 0.25).update(ctx, self.q)
        err = (
            (predicted - net.normalize(self.q, self.action)[:, : net.cfg.period])
            .abs()
            .mean((1, 2))
        )
        is_reset = physical.bool()
        pos = is_reset & (phase == 2)
        neg = is_reset & (phase == 1)
        tpr = (p[pos] > net.cfg.threshold).float().mean()
        tnr = (p[neg] <= net.cfg.threshold).float().mean()
        demo = err[~is_reset].mean()
        retry = err[is_reset & teach.bool()].mean()
        # Check the full two-decision route instead of assuming the pointer
        # already reached the lift verifier at an empty approach.
        initial = goals[text[neg], 0]
        approach = net.progress(net.bottleneck(self.patches[neg], initial), initial)
        route = (
            ((approach.sigmoid() > net.cfg.threshold) & (p[neg] <= net.cfg.threshold))
            .float()
            .mean()
        )
        score = demo + 0.2 * retry + 0.1 * (1.0 - (tpr + tnr) / 2.0)
        if not self.lift_only:
            score = score + 0.025 * (1 - route)
        result = {
            "val_demo_l1": float(demo),
            "val_retry_l1": float(retry),
            "val_gate_tpr": float(tpr),
            "val_gate_tnr": float(tnr),
            "val_route": float(route),
            "selection": float(score),
        }
        if not all(np.isfinite(x) for x in result.values()):
            raise ValueError("Invalid validation subset")
        net.train()
        return result
