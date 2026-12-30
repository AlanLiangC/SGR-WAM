"""Second query of the frozen motion matcher after 24 controls."""

from pathlib import Path

import torch

from ..large.vision import compact, unpack
from .evaluate import read
from .generate import interpolate, resources
from .model import PERIOD, direction, project

CUT = 24 // PERIOD


def blend(q, scores, targets, temperature):
    """Interpolate to absolute targets so a new query can correct prior drift."""
    weight = (scores / temperature).softmax(-1)
    knots = (weight @ targets.flatten(1)).reshape(len(q), CUT, 14)
    return interpolate(q, knots), weight.square().sum(1).reciprocal()


class Refresh:
    @torch.inference_mode()
    def __init__(self, root, device="cuda"):
        root = Path(root)
        meta, models, norm, groups, val, controls, _ = resources(root, device)
        self.tasks = meta["tasks"]
        self.norm = norm
        self.nets = models["match"]
        self.temperature = read(root / "calibration.json")["temperature"]["attention"]
        self.bank = {}
        for task in self.tasks:
            rows = groups[task, CUT]
            if not rows or set(rows) & {i + CUT for i in val[task]}:
                raise ValueError("Invalid demonstration bank")
            start, delta = controls(rows)
            targets = (
                start[:, None]
                + delta.reshape(len(rows), -1, 14)[:, :CUT] * norm["scale"]
            )
            keys = [direction(net.action(delta)).T.contiguous() for net in self.nets]
            self.bank[task] = keys, targets

    @torch.inference_mode()
    def score(self, task, image, q, keys):
        text = self.norm["text"][self.tasks.index(task)].expand(len(q), -1)
        state = (q - self.norm["mean"]) / self.norm["std"]
        scores = [
            direction(net.policy(image, text, state)[1]) @ key
            for net, key in zip(self.nets, keys, strict=True)
        ]
        return torch.stack(scores).mean(0)

    @torch.inference_mode()
    def query(self, task, image, q):
        keys, targets = self.bank[task]
        return blend(q, self.score(task, image, q, keys), targets, self.temperature)

    @torch.inference_mode()
    def __call__(self, core, task, rgb, joints):
        from ..feedback.rolling import encode_image

        x = project(unpack(compact(encode_image(core, rgb)))).float()
        q = torch.as_tensor(joints, device=x.device, dtype=torch.float32)[None]
        motion, size = self.query(task, x, q)
        return motion[0].cpu().numpy(), float(size[0])
