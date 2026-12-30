"""An action-conditioned visual verifier and spatial goals inside the action expert."""

from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from ..binding.model import project
from ..binding.spatial import Spatial, heatmap
from ..feedback.alignment import Goals
from ..feedback.model import ContactWAM, outcome_loss
from ..large.model import mlp
from . import CONTROL, digest, read
from .prepare import BASE


def prior_files():
    path = Path("runs/generalization")
    selected = read(path / "selected-v5.json")
    root = path / selected["path"]
    spatial = Path("runs/spatial")
    return {
        "visual": spatial / "models/goal-17/model.safetensors",
        "norm": spatial / "normalization.safetensors",
        "contact": root / "policy.safetensors",
        "meta": root / "policy.json",
    }


def init_priors():
    files = prior_files()
    config = read(files["meta"])
    if (
        not all(config[k] for k in ("head", "choices", "language"))
        or config["weights_sha256"] != digest(files["contact"])
        or config["controls"] != read(BASE)["sources"][str(CONTROL)]
        or digest(files["visual"])
        != read(Path("runs/spatial/calibration.json"))["runs"]["goal-17"]["sha"]
    ):
        raise ValueError("Incorrect spatial or outcome initialization")
    teacher = ContactWAM(config["stats"], head=True, choices=True, language=True)
    teacher.load_state_dict(load_file(files["contact"]), strict=True)
    spatial = Spatial("goal")
    spatial.load_state_dict(load_file(files["visual"]), strict=True)
    del spatial.action
    return teacher, spatial, load_file(files["norm"])


def masked(x, valid):
    w = valid.float()
    return (x * w).sum() / w.sum().clamp_min(1)


class Semantic(nn.Module):
    """The only time-dependent inputs are observations and commands already issued."""

    def __init__(self):
        super().__init__()
        prior, self.spatial, norm = init_priors()
        self.evidence = prior.evidence
        self.language = True
        self.world = prior.world
        self.branch = prior.branch
        self.verify = prior.verify
        self.goals = Goals()
        self.goals.intent = prior.intent
        self.goals.inverse = prior.inverse
        self.register_buffer("scale", prior.scale)
        for k in ("mean", "std", "scale"):
            self.register_buffer("spatial_" + k, norm[k].float())
        self.condition = mlp(128 + 192 + 4, 384, 192)
        self.goal_state = nn.LayerNorm(192)
        # Goals.inject has a zero-initialized final projection. The first
        # common-clock prediction is the unmodified released action expert.

    outcome = ContactWAM.outcome
    risk = ContactWAM.risk
    crossed_risks = ContactWAM.crossed_risks

    def forward(self, z, q, state, text, language, past, past_q, past_u, has_past):
        h = self.evidence(z.float(), q, language.float())
        _, key, knots, heat = self.spatial.attend(
            project(z.float()),
            language.float(),
            (q - self.spatial_mean) / self.spatial_std,
        )
        # No history is represented by zero features even on reset minibatches.
        history = has_past[:, None].float()
        if self.training:
            history = history * (torch.rand_like(history) >= 0.25)
        before = self.evidence(past.float(), past_q, language.float())
        expected, _, pred_fail = self.outcome(before, past_q, past_u)
        consequence = self.risk(before, past_q, past_u, expected)
        # The outcome target keeps the issuing command's wrist selection.
        # Opening a gripper may change the selection in h itself. Compare the
        # same views here, and keep the present query for contact and goals.
        observed = self.evidence(z.float(), past_q, language.float())
        gap = (observed - expected) * history
        fail = self.verify(h).float()
        signals = torch.cat(
            [
                fail.sigmoid(),
                history * pred_fail[:, None].sigmoid(),
                history * consequence[:, None].sigmoid(),
                history,
            ],
            1,
        )
        summary = self.condition(torch.cat([key, gap, signals], 1))
        instruction = (
            self.goals.instruction(text.float()) + self.goal_state(summary)[:, None]
        )
        residual, goal, desired = self.goals(instruction, z.float(), h, state.float())
        return {
            "residual": residual,
            "h": h,
            "goal": goal,
            "desired": desired,
            "fail": fail.flatten(),
            "gap": gap,
            "heat": heat,
            "knots": knots,
        }

    def supervised(self, p, b, prediction, representable=None):
        q, u, seen = b["q"], b["u"], b["seen"]
        n = len(q)
        with torch.no_grad():
            target = self.evidence(
                b["goals"].flatten(0, 1).float(),
                q.repeat_interleave(4, 0),
                b["language"].float().repeat_interleave(4, 0),
            ).unflatten(0, (n, 4))
        rel = (u - q[:, None]) / self.scale
        inverse, goals = self.goals.loss(
            p["h"], p["goal"], p["desired"], target, rel, seen.float()
        )
        # Future views and clean commands enter only loss terms. Predict the next
        # semantic state both from the executed command and the model's x0 estimate.
        true_future, _, after = self.outcome(p["h"], q, u)
        estimate, _, _ = self.outcome(p["h"], q, prediction)

        def world_error(value, valid):
            return masked(
                F.smooth_l1_loss(
                    value.float(), target[:, 0].float(), reduction="none"
                ).mean(-1),
                valid,
            )

        valid = seen[:, 0] if representable is None else (seen[:, 0] & representable)
        consequence = world_error(estimate, valid)
        dynamics = world_error(true_future, seen[:, 0])
        # A successful demonstration is evidence for retention. It says nothing
        # about which object is grasped, or whether it is grasped at every tick.
        ordinary = b["kind"] != 2
        retain = masked(F.softplus(p["fail"]), ordinary) + masked(
            F.softplus(after), ordinary & (b["length"] >= 8)
        )
        semantic = goals + 0.25 * inverse + dynamics + consequence + 0.2 * retain
        uv = heatmap(b["uv"], self.spatial.points)
        visible = b["remaining"][:, None] > b["remaining"].new_tensor([24, 24, 48, 48])
        spatial = masked(-(uv * p["heat"][:, :4].log_softmax(-1)).sum(-1), visible)
        knots = p["knots"].view(n, 6, 14)[:, :4]
        motion = (u[:, 7::8] - q[:, None]) / self.spatial_scale
        spatial = spatial + masked(
            F.smooth_l1_loss(knots, motion, beta=0.08, reduction="none").mean(-1),
            seen & (b["kind"][:, None] == 0),
        )
        return spatial, semantic, consequence

    def paired(self, pair, choice):
        q = pair["q"].repeat_interleave(2, 0)
        text = pair["language"].float().repeat_interleave(2, 0)
        z = pair["z"]
        if self.training:
            z = z + 0.04 * torch.randn_like(z[:, :1])
        h = self.evidence(z.flatten(0, 1).float(), q, text)
        actions = pair["u"].repeat_interleave(2, 0)
        future, now, after = self.outcome(h, q, actions)
        risk = self.risk(h, q, actions, future)

        def classify(logits):
            good, missed = logits.view(-1, 2).unbind(1)
            clean = pair["clear"]
            return (
                masked(F.softplus(good), clean)
                + F.softplus(-missed).mean()
                + masked(F.softplus(2 + good - missed), clean)
            )

        with torch.no_grad():
            target = self.evidence(pair["target"].flatten(0, 1).float(), q, text)
        world = masked(
            F.smooth_l1_loss(future.float(), target.float(), reduction="none").mean(-1),
            pair["has_next"].repeat_interleave(2),
        )
        compare = self.crossed_risks(
            torch.cat((choice["intact"], choice["z"])).float(),
            dict(
                choice,
                language=choice["language"].float(),
                intact=torch.arange(len(choice["q"]), device=q.device),
                z=torch.arange(len(choice["q"]), device=q.device) + len(choice["q"]),
            ),
        )
        outcome = outcome_loss(compare, choice["outcomes"])
        loss = (
            classify(now)
            + 0.5 * classify(after)
            + 0.25 * classify(risk)
            + world
            + 0.25 * outcome
        )
        return loss, now.view(-1, 2), compare, outcome
