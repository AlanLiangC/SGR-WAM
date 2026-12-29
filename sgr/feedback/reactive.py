"""Veto a proposed continuation with visual evidence, then resample from the resulting state."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from ..flow import RollingBuffer
from ..large.vision import compact, compose, unpack
from . import RELEASE
from .contact import CLOSED, ContactMemory, Progress
from .model import ContactWAM


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def decide(current, future, mode):
    if mode == "current":
        return current
    if mode == "future":
        return future
    if mode == "joint":
        return 0.5 * (current + future)
    raise ValueError("Unknown verification mode")


class Reactive:
    def __init__(self, path: Path, shared=None):
        from .foundation import Prior

        self.info = json.loads((path / "policy.json").read_text())
        self.sha = self.info["weights_sha256"]
        if self.info["format"] not in (
            "sgr-feedback-v3",
            "sgr-feedback-v4",
            "sgr-feedback-v5",
        ):
            raise ValueError("Expected an SGR feedback model")
        if (
            self.info["prior"] != "fastwam-384-release"
            or self.info["release"] != RELEASE
        ):
            raise ValueError("Incorrect base model")
        if not 0 <= self.info["threshold"] <= 1 or self.info["threshold_age"] < 0:
            raise ValueError("Invalid decision threshold")
        self.rolling = self.info["format"] == "sgr-feedback-v4"
        adapters = None
        if shared:
            if shared.info != self.info:
                raise ValueError("Policies cannot mix weights or scheduling settings")
            self.model = shared.model
        else:
            weight = path / "policy.safetensors"
            if digest(weight) != self.sha:
                raise ValueError("Feedback checkpoint changed")
            net = ContactWAM(
                self.info["stats"],
                self.info["head"],
                choices=self.info.get("choices", False),
                language=self.info.get("language", False),
            )
            state = load_file(weight)
            if self.rolling:
                adapters = {
                    k.removeprefix("align."): v
                    for k, v in state.items()
                    if k.startswith("align.")
                }
                state = {
                    k.removeprefix("teacher."): v
                    for k, v in state.items()
                    if k.startswith("teacher.")
                }
            net.load_state_dict(state)
            self.model = (
                net.requires_grad_(False)
                .eval()
                .cuda()
                .to(memory_format=torch.channels_last)
            )
        prior = shared.prior if shared else None
        if self.rolling:
            from .rolling import Rolling

            self.prior = Rolling(self.info["rolling"], adapters, self.model, prior)
        else:
            self.prior = Prior(prior, sampling=self.info.get("sampling"))

    def reset(self, prompt):
        self.prior.reset(prompt)
        self.language = None
        if self.model.language:
            from .language import pooled

            self.language = pooled(self.prior.ctx)[None].to("cuda", torch.bfloat16)
        self.streak = 0
        self.progress = Progress(self.info["stats"]["scale"])
        self.memory = ContactMemory()
        self.flow = None
        self.generator = torch.Generator(device="cuda").manual_seed(0)
        self.step = 0
        self.stage = 0
        return self.sha

    def encode(self, rgb, q):
        x = torch.as_tensor(compose(rgb), device=q.device, dtype=torch.bfloat16)
        x = x.permute(2, 0, 1)[None, :, None].contiguous() * (2 / 255) - 1
        vae = self.prior.model.net.vae
        z = vae.model.encode(x, vae.scale)[:, :, 0].contiguous()
        return self.model.evidence(unpack(compact(z)), q, self.language)

    def begin(self, h, q):
        ref = self.memory.reference
        if ref is not None:
            self.reference = torch.as_tensor(ref, device=q.device)[None]
        else:
            self.reference = self.model.reference(h, q)
        self.origin = q.clone()
        self.flow = RollingBuffer(self.model, self.generator, self.info["noise_scale"])

    def correct(self, h, q):
        stage = torch.tensor([self.stage], device=q.device)
        ctx = self.model.context(h, q, self.reference, self.origin, stage)
        u = self.flow.update(ctx, q)
        cmd = (q[:, None] + u * self.model.scale).clamp(self.model.low, self.model.high)
        steps = self.flow.steps
        self.stage += 1
        if self.stage == 3:
            self.flow = None
            self.stage = 0
        return cmd[0].float().cpu().numpy(), steps

    @torch.inference_mode()
    def propose(self, rgb, joints):
        start = time.monotonic()
        proposal = None
        fresh = False
        active = bool((joints[6::7] < CLOSED).any())
        cold = self.step == 0 and active
        mode = self.info.get("verification", "joint")
        query = (
            mode != "off"
            and self.flow is None
            and active
            and (
                cold
                or (
                    self.memory.reference is not None
                    and self.memory.age >= self.info["threshold_age"]
                )
            )
        )
        if not query:
            self.streak = 0
        if self.flow is None:
            proposal, fresh = self.prior.next(rgb, joints, self.step)
        motion = (
            self.progress.update(joints, proposal)
            if self.info.get("motion_floor")
            else None
        )
        idle = motion is not None and motion < self.info["motion_floor"]
        q = torch.as_tensor(joints, device="cuda", dtype=torch.float32).view(1, 14)
        cost = getattr(self.prior, "euler_steps", 10) if fresh else 0
        event = {
            "step": self.step,
            "proposed": fresh,
            "verified": query,
            "age": self.memory.age,
            "retry": False,
            "buffer_reset": False,
            "euler_steps": cost,
            "nominal_euler": cost,
            "retry_p": None,
            "gate": None,
            "forecast": None,
            "recovery_block": None,
        }
        if self.info.get("motion_floor"):
            event.update(motion=motion, stalled=idle)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if query and self.rolling:
                h = self.model.evidence(self.prior.latent, q)
            elif query or self.flow is not None:
                h = self.encode(rgb, q)
            if query:
                nominal = torch.as_tensor(proposal, device=q.device)[None]
                _, p, after = self.model.outcome(h, q, nominal)
                score = decide(p, after, mode).sigmoid().item()
                if not np.isfinite(score):
                    raise RuntimeError("Non-finite guard")
                event.update(
                    retry_p=score,
                    gate=1 - p.sigmoid().item(),
                    forecast=1 - after.sigmoid().item(),
                    precontact=not cold,
                )
                self.streak = self.streak + 1 if score >= self.info["threshold"] else 0
                event["streak"] = self.streak
                confirmed = self.streak >= self.info.get("confirm", 1)
                if (confirmed and not self.info.get("stalled_only")) or idle:
                    self.begin(h, q)
            if self.flow is not None:
                block = self.stage
                correction, steps = self.correct(h, q)
                accept = True
                if block == 0 and self.info.get("choices"):
                    alt = torch.as_tensor(correction, device=q.device)[None]
                    risks = self.model.risk(
                        h.expand(2, -1), q.expand(2, -1), torch.cat((nominal, alt))
                    )
                    if not torch.isfinite(risks).all():
                        raise ValueError("Invalid candidate outcome")
                    prefer = bool(risks[0] > risks[1])
                    accept = prefer or idle
                    before, after = risks.sigmoid().tolist()
                    event.update(
                        continue_risk=before, correction_risk=after, preferred=prefer
                    )
                if accept:
                    if block == 0:
                        self.prior.discard()
                        self.streak = 0
                    proposal = correction
                    event.update(
                        retry=True,
                        recovery_block=block,
                        buffer_reset=block == 0,
                        hand_back=self.flow is None,
                    )
                else:
                    self.stage, self.flow = 0, None
                event.update(euler_steps=cost + steps, recovery_euler=steps)
        if proposal is None or not np.isfinite(proposal).all():
            raise RuntimeError("Non-finite control")
        for a in proposal:
            self.memory.observe(a)
        self.step += len(proposal)
        event["latency_ms"] = 1000 * (time.monotonic() - start)
        return proposal, event
