"""Generate corrections from training demonstrations aligned to the observed prefix."""

from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from ..large.vision import compact, unpack
from .evaluate import read
from .generate import interpolate, resources
from .model import direction, project


class Bridge:
    @torch.inference_mode()
    def __init__(self, source=Path("runs/generation"), device="cuda"):
        meta, models, norm, groups, _, controls, _ = resources(source, device)
        self.nets = models["match"]
        self.norm = norm
        self.tasks = meta["tasks"]
        self.labels = meta["sentences"]
        self.tau = read(source / "calibration.json")["temperature"]["attention"]
        self.table = np.load("cache/rt50/controls.npy", mmap_mode="r")
        language = load_file("cache/generalization/language.safetensors")[
            "language"
        ].float()
        text = direction(norm["text"].cpu())
        self.bank = {}
        for i, t in enumerate(self.tasks):
            episodes = [
                e for e in meta["episodes"] if e["task"] == t and e["id"] % 20 != 19
            ]
            rows = np.array(groups[t, 0])
            if [e["start"] for e in episodes] != rows.tolist() or groups[t, 3] != (
                rows + 3
            ).tolist():
                raise ValueError("Inconsistent demonstration IDs")
            keys = []
            for shift in (0, 3):
                _, u = controls(groups[t, shift])
                keys.append(
                    [direction(net.action(u)).T.contiguous() for net in self.nets]
                )
            # Prefer captions specific to this skill among visually matched demos.
            ids = torch.tensor([e["text"] for e in episodes])
            agreement = direction(language[ids.flatten()]) @ text.T
            target = agreement[:, i].clone()
            agreement[:, i] = -torch.inf
            margin = (target - agreement.max(-1).values).reshape_as(ids)
            end = np.array([e["start"] + e["n"] - 1 for e in episodes])
            self.bank[t] = (keys, ids, margin, rows, end)

    @torch.inference_mode()
    def __call__(self, core, task, images, q):
        from ..feedback.rolling import encode_image

        keys, ids, margin, rows, end = self.bank[task]
        z = torch.cat([encode_image(core, img) for img in images])
        x = project(unpack(compact(z))).float()
        text = self.norm["text"][self.tasks.index(task)].expand(2, -1)
        state = (
            torch.as_tensor(q[:2], device=x.device) - self.norm["mean"]
        ) / self.norm["std"]
        votes = []
        for i, net in enumerate(self.nets):
            h = direction(net.policy(x, text, state)[1])
            votes.append(torch.stack([h[j] @ keys[j][i] for j in range(2)]))
        logits = torch.stack(votes).mean(0).sum(0) / self.tau
        top = logits.topk(16)
        choices = top.indices.cpu()
        idx = margin[choices].argmax()
        caption = self.labels[int(ids[choices].flatten()[idx])]
        weights = top.values.softmax(0).cpu().numpy()
        chosen = choices.numpy()
        pos = rows[chosen, None] + np.arange(6, 16)
        index = np.minimum(pos, end[chosen, None])
        knots = self.table[index, :14]
        # Avoid interpolating rotations across different angle representations.
        delta = knots - knots[:1]
        rotation = (np.arange(14) % 7) != 6
        delta[..., rotation] = (delta[..., rotation] + np.pi) % (2 * np.pi) - np.pi
        goal = knots[0] + np.einsum("n,ntj->tj", weights, delta)
        d = goal[0] - q[2]
        d[rotation] = (d[rotation] + np.pi) % (2 * np.pi) - np.pi
        goal += q[2] + d - goal[0]
        # Allow a full chunk for the approach before following the aligned suffix.
        lead = np.linspace(q[2], goal[0], 25, dtype=np.float32)[1:]
        suffix = interpolate(
            torch.tensor(goal[:1]), torch.tensor(goal[None, 1:])
        ).numpy()[0]
        return {
            "caption": caption,
            "path": np.vstack([lead, suffix]).astype(np.float32),
            "effective": float(1 / (weights @ weights)),
        }
