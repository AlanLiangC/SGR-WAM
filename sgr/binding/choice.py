"""Learn whether to change an action proposal from paired native outcomes.

The deployment boundary is the observation after the 24th command. Only
proposals made at that instant and earlier observations enter the score.
"""

from pathlib import Path

import numpy as np
import torch

from ..large.vision import compact, unpack
from .data import action_delta
from .evaluate import read
from .generate import resources
from .model import direction, project


def pose(q):
    # Joint rotations are periodic. Include the two linear gripper targets.
    angles = q.reshape(*q.shape[:-1], 2, 7)
    scales = q.new_tensor([1, 1, 0.85, 0.4, 0.35, 0.23])
    a = angles[..., :6]
    return torch.cat(
        (a.cos() * scales, a.sin() * scales, angles[..., 6:] * 0.35), -1
    ).flatten(-2)


class Evidence:
    @torch.inference_mode()
    def __init__(self, source, device):
        self.device = device
        meta, models, self.norm, groups, val, controls, _ = resources(source, device)
        self.nets = models["match"]
        self.tau = read(source / "calibration.json")["temperature"]["attention"]
        self.tasks = meta["tasks"]
        self.bank = {}
        for t in self.tasks:
            base = groups[t, 0]
            if set(base).intersection(val[t]) or [i + 3 for i in base] != groups[t, 3]:
                raise ValueError("Demo split or timing mismatch")
            keys = []
            for tick in (0, 3):
                q, u = controls(groups[t, tick])
                keys.append(
                    [direction(net.action(u)).T.contiguous() for net in self.nets]
                )
                if tick == 0:
                    track = q[:, None] + u.reshape(-1, 6, 14) * self.norm["scale"]
                    lo = pose(track[:, :3]).flatten(1)
                    hi = pose(track[:, 3:]).flatten(1)
            self.bank[t] = (keys, lo, hi)

    @torch.inference_mode()
    def features(self, task, images, q, actions):
        """Return one row per option. q includes the initial and current state."""
        keys, lo, hi = self.bank[task]
        device = self.device
        q = torch.as_tensor(q, device=device, dtype=torch.float32)
        u = torch.as_tensor(actions, device=device, dtype=torch.float32)
        if (
            q.shape != (2, 14)
            or u.shape[1:] != (48, 14)
            or not torch.equal(u[:, :24], u[:1, :24].expand(len(u), -1, -1))
        ):
            raise ValueError("Options must start at the same control boundary")
        text = self.norm["text"][self.tasks.index(task)].expand(2, -1)
        state = (q - self.norm["mean"]) / self.norm["std"]
        view = images.to(device).float()
        path = u[:, 7::8]
        delta = action_delta(q[:1].expand(len(path), -1), path, self.norm["scale"])
        similarities = []
        match = []
        regress = []
        for i, net in enumerate(self.nets):
            _, h, pred = net.policy(view, text, state)
            h = direction(h)
            similarities.append(torch.stack([h[j] @ keys[j][i] for j in range(2)]))
            match.append(direction(net.action(delta)) @ h[0])
            regress.append((delta - pred[:1]).square().mean(1).sqrt())
        scores = torch.stack(similarities).mean(0) / self.tau
        p = pose(path).flatten(2)
        first = torch.cdist(
            p[:1, :3].flatten(1), lo, compute_mode="donot_use_mm_for_euclid_dist"
        )[0]
        after = torch.cdist(
            p[:, 3:].flatten(1), hi, compute_mode="donot_use_mm_for_euclid_dist"
        )
        joint = (after.square() + first.square()).sqrt()
        prior = (scores.mean(0)).softmax(-1)
        posterior = (
            scores.mean(0)
            - 0.5 * (first / first.kthvalue(10).values.clamp_min(0.01)).square()
        ).softmax(-1)
        x = {
            "match": torch.stack(match).mean(0),
            "regression_error": torch.stack(regress).mean(0),
            "demo_distance": after.topk(5, largest=False).values.mean(1),
            "path_distance": joint.topk(5, largest=False).values.mean(1),
            "initial_distance": after @ scores[0].softmax(-1),
            "live_distance": after @ scores[1].softmax(-1),
            "joint_distance": after @ prior,
            "conditional_distance": after @ posterior,
            "visual_mode": scores.mean(0)[after.argmin(-1)],
            "initial_speed": (pose(u[:, 24]) - pose(q[1:])).norm(dim=1),
            "movement": (pose(u[:, -1]) - pose(q[1:])).norm(dim=1),
        }
        return {k: a.cpu().numpy() for k, a in x.items()}


def preference(a, b):
    """Positive features favor the second option. No subsequent rollout state."""
    return np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)


def fit(x, outcome, penalty):
    """L2-regularized conditional logit. Tied terminal outcomes carry no preference."""
    from scipy.optimize import minimize
    from scipy.special import expit

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(outcome, dtype=np.float64)
    if not np.isin(y, [-1, 0, 1]).all() or not np.isfinite(x).all() or len(x) != len(y):
        raise ValueError("Invalid training comparisons")
    scale = np.sqrt((x**2).mean(axis=0)).clip(1e-5)
    z = (x / scale).clip(-5, 5)
    signed = z[y != 0] * y[y != 0, None]
    if not len(signed):
        raise ValueError("No differing outcomes")

    def objective(w):
        logits = signed @ w
        loss = np.logaddexp(0, -logits).sum() + 0.5 * penalty * (w @ w)
        return loss, penalty * w - signed.T @ expit(-logits)

    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return {
        "coefficients": result.x.tolist(),
        "scale": scale.tolist(),
        "pairs": len(y),
        "disagreements": len(signed),
        "penalty": penalty,
    }


def score(model, x):
    z = (np.asarray(x, dtype=np.float64) / np.asarray(model["scale"])).clip(-5, 5)
    return z @ np.asarray(model["coefficients"], dtype=np.float64)


class Ranker:
    """Choose the controller at t=24. This interface has no scene key or result."""

    def __init__(self, root):
        import hashlib

        from ..feedback import RELEASE, manifest_hash
        from ..feedback.intent import Intent

        self.root = Path(root)
        self.model = read(self.root / "ranker.json")
        if self.model["release"] != RELEASE:
            raise ValueError("Changed action backbone")
        path = self.root / "intent.safetensors"
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.model["intent"]:
            raise ValueError("Intent decoder changed")
        self.intent = Intent(path)
        self.evidence = Evidence(Path("runs/generation"), "cuda")
        self.signature = manifest_hash(self.model)

    @torch.inference_mode()
    def decide(self, prior, images, states, options):
        from ..feedback.rolling import encode_image

        raw = torch.cat([encode_image(prior.model.net, img) for img in images])
        task, margin = self.intent(prior.ctx, raw[:1])
        view = project(unpack(compact(raw))).float()
        feats = self.evidence.features(task, view, states, options)
        x = np.stack([feats[k] for k in self.model["columns"]]).T
        dx = preference(x[0], x[1])
        value = float(score(self.model, dx))
        return {
            "inferred": task,
            "confidence": margin,
            "preference": value,
            "select_pool": bool(margin >= self.model["minimum_margin"] and value > 0),
            "ranker": self.signature,
            "comparison": dx.tolist(),
        }
