"""Instruction, RGB and current joints only. Each environment owns its pointer and buffer."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file

from .flow import RollingBuffer
from .language import embed
from .model import WAM, Config
from .observations import text


class Bundle:
    def __init__(self, path, device=None):
        path = Path(path)
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.info = json.loads((path / "policy.json").read_text())
        weights = path / "policy.safetensors"
        if (
            self.info["format"] != "sgr-reactive-v2"
            or self.info["weights_sha256"]
            != hashlib.sha256(weights.read_bytes()).hexdigest()
        ):
            raise ValueError(f"Wrong checkpoint or digest {path}")
        state = load_file(weights)
        self.tokens = dict(
            zip(self.info["sentences"], state.pop("instruction_tokens"), strict=True)
        )
        cfg = Config(**self.info["config"])
        self.net = WAM(cfg, self.info["stats"])
        self.net.load_state_dict(state)
        self.net.eval().to(self.device)
        self.net.vision.to(memory_format=torch.channels_last)
        self.period = cfg.period
        self.cache = {}

    @torch.inference_mode()
    def instruction(self, sentence):
        sentence = text(sentence)
        if sentence not in self.cache:
            if sentence not in self.tokens:
                self.tokens[sentence] = embed([sentence], device=self.device)[0]
            self.cache[sentence] = self.net.instruction(
                self.tokens[sentence][None].to(self.device)
            )
        return self.cache[sentence]


def advance(current, probability, cfg):
    return (current + (probability > cfg.threshold).long()).clamp_max(cfg.slots - 1)


class Policy:
    def __init__(self, bundle, variant="full", seed=0):
        if variant not in {"full", "ungated", "chunk"}:
            raise ValueError(variant)
        self.bundle, self.net = bundle, bundle.net
        self.device = bundle.device
        self.variant = variant
        self.rng = torch.Generator(device=self.device).manual_seed(seed)
        self.noise_scale = float(bundle.info["noise_scale"])
        self.reset()

    def reset(self):
        self.slot = torch.zeros(1, device=self.device, dtype=torch.long)
        self.flow = RollingBuffer(self.net, self.rng, self.noise_scale)
        self.sentence = None
        self.tick = 0
        self.buffer = []

    @torch.inference_mode()
    def observe(self, rgb, q, sentence):
        if self.sentence is not None and sentence != self.sentence:
            self.reset()
        self.sentence = sentence
        goals = self.bundle.instruction(sentence).goals[0]
        patches = self.net.visual_tokens(torch.as_tensor(rgb[None], device=self.device))
        old = self.slot
        target = goals.index_select(0, old)
        z = self.net.bottleneck(patches, target)
        p = self.net.progress(z, target).sigmoid()
        if self.variant == "ungated":
            self.slot = self.net.phase(z).argmax(1)
        else:
            self.slot = advance(old, p, self.net.cfg)
        active = goals.index_select(0, self.slot)
        q = torch.as_tensor(q[None], dtype=torch.float32, device=self.device)
        return self.net.context(z, active, q, p), q, z, target, old, p

    @torch.inference_mode()
    def propose(self, rgb, q, sentence):
        begin = perf_counter()
        ctx, q, z, target, old, p = self.observe(rgb, q, sentence)
        if self.variant == "chunk" and self.buffer:
            # A matched open-loop ablation keeps the 24 precomputed commands.
            command = self.buffer.pop(0)
            steps = 0
        else:
            blocks = 1
            if self.variant == "chunk":
                self.flow = RollingBuffer(self.net, self.rng, self.noise_scale)
                blocks = self.flow.k
            steps = 0
            for _ in range(blocks):
                output = self.flow.update(ctx, q)
                self.buffer.append(self.net.decode(q, output))
                steps += self.flow.steps
            command = self.buffer.pop(0)
        z_hat = self.net.future(z, target, self.net.normalize(q, command))
        predicted = self.net.progress(z_hat, target).sigmoid()
        data = (
            torch.cat([old.float(), self.slot.float(), p, predicted, command.flatten()])
            .cpu()
            .numpy()
        )
        if not np.isfinite(data).all():
            raise RuntimeError("Invalid policy output")
        info = {
            "step": self.tick,
            "query": int(data[0]),
            "slot": int(data[1]),
            "gate": float(data[2]),
            "forecast": float(data[3]),
            "advanced": bool(data[1] > data[0]),
            "euler_steps": steps,
            "latency_ms": 1000 * (perf_counter() - begin),
        }
        self.tick += self.net.cfg.period
        return data[4:].reshape(self.net.cfg.period, -1), info
