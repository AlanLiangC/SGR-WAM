"""Shared closed-loop intervention. No task IDs, evaluator feedback, or stored actions."""

import json
import time
import torch
from safetensors.torch import load_file

from ..flow import RollingBuffer
from ..large.policy import Policy
from ..large.train import digest
from .model import Correction


class TransferPolicy(Policy):
    def __init__(self, path):
        meta = json.loads((path / "policy.json").read_text())
        setup = meta["adaptation"]
        super().__init__((path / setup["base"]).resolve())
        if (
            self.info["weights_sha256"] != setup["base_digest"]
            or self.info["stats"] != meta["stats"]
        ):
            raise ValueError("Changed nominal model")
        weight = path / "policy.safetensors"
        if meta["format"] != "sgr-rt50-v2" or digest(weight) != meta["weights_sha256"]:
            raise ValueError("Changed correction weights")
        self.info = meta
        self.adapter = Correction(
            meta["stats"],
            language=setup["mode"] in ("bound", "swapped"),
            continuation=bool(setup.get("follow_windows")),
        )
        self.adapter.load_state_dict(load_file(weight))
        self.adapter.requires_grad_(False).eval().cuda().to(
            memory_format=torch.channels_last
        )

    def reset(self, sentence):
        self.recovering = False
        self.consecutive = 0
        return super().reset(sentence)

    def act(self, z, q, begin):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, logits = self.adapter.observe(z, self.caption)
            limit = self.info.get("recovery_horizon", 0)
            # End the continuation at its training horizon and recheck fresh
            # visual evidence instead of extrapolating the tracking classifier.
            expired = limit and self.consecutive >= limit
            if self.recovering and hasattr(self.adapter, "follow") and not expired:
                h, logits = self.adapter.tracking(h, q, self.origin)
            if expired:
                self.recovering = False
                self.flow = RollingBuffer(
                    self.net, self.flow.generator, self.info["noise_scale"]
                )
                self.consecutive = 0
            risk = float(logits.sigmoid().item())
            if not 0 <= risk <= 1:
                raise ValueError("Nonfinite verification")
            action, event = self.route(z, q, h, risk, begin)
            if expired:
                event.update(reverified=True, buffer_reset=True)
            self.consecutive = (
                self.consecutive + self.net.cfg.period if self.recovering else 0
            )
            return action, event

    def route(self, z, q, h, risk, begin):
        retry = risk >= 0.5
        switch = retry != self.recovering
        if switch:
            self.origin = q.clone()
            # An unfinished continuation would otherwise bias a newly requested retry.
            self.flow = RollingBuffer(
                self.adapter if retry else self.net,
                self.flow.generator,
                self.info.get("correction_noise", self.info["noise_scale"])
                if retry
                else self.info["noise_scale"],
            )
        self.recovering = retry
        if not retry:
            action, event = super().act(z, q, begin)
        else:
            old, self.slot = self.slot, 0
            u = self.flow.update(self.adapter.context(h, q), q)
            cmd = self.net.decode(q, u)
            if not torch.isfinite(cmd).all():
                raise ValueError("Invalid correction")
            # Log the frozen model's estimated outcome separately from the veto.
            g = self.goals[old : old + 1]
            obs = self.net.bottleneck(z, g)
            nominal = float(self.net.progress(obs, g).sigmoid().item())
            after = self.net.future(obs, g, self.net.normalize(q, cmd))
            forecast = float(self.net.progress(after, g).sigmoid().item())
            action = cmd[0].cpu().numpy()
            event = dict(
                step=self.step,
                query=old,
                slot=0,
                gate=nominal,
                forecast=forecast,
                advanced=False,
                euler_steps=self.flow.steps,
                latency_ms=1000 * (time.perf_counter() - begin),
            )
            self.step += self.net.cfg.period
        event.update(retry=retry, retry_p=risk, buffer_reset=switch)
        return action, event
