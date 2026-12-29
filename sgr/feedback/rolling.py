"""Streaming inference with a new visual prefill every eight commands."""

import numpy as np
import torch
from nomoswam.semantic.rt_wam import Codec, backbone, prefill

from ..large.vision import compact, compose, unpack
from . import stair
from .alignment import Align
from .foundation import Text


def encode_image(core, rgb):
    x = torch.from_numpy(compose(rgb)).permute(2, 0, 1)[None]
    x = x.to(core.device, torch.bfloat16) * (2 / 255) - 1
    return core._encode_input_image_latents_tensor(x)[:, :, 0].contiguous()


def condition(core, align, teacher, z, q, state, text, language):
    cache = prefill(core, z[:, :, None], state, text)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        h = teacher.evidence(z, q)
        residual, _, _ = align.goals(language, z, h, state)
    return cache, residual


def denoise(core, context, x, steps, cold):
    """Reference implementation, also used by trajectory validation."""
    cache, residual = context
    for i, j in stair.ticks(cold, steps):
        sig, active = stair.clock(
            x.new_full((len(x),), i), x.new_full((len(x),), j), steps
        )
        v = stair.velocity(core, cache, x.to(torch.bfloat16), sig, residual)
        x = stair.advance(x, v, active, steps)
    return x


class Runtime:
    """One graph set per model. Caller-owned buffers are never shared between episodes."""

    def __init__(self, cfg, weights, teacher):
        self.net = backbone("cuda")
        self.codec = Codec()
        self.align = Align(self.net, cfg, self.codec)
        if weights is not None:
            self.align.load_state_dict(weights, strict=True)
        self.net.eval().requires_grad_(False)
        self.align.eval().requires_grad_(False)
        self.teacher = teacher
        self.steps = cfg["steps"]
        self.graph = None
        torch.cuda.empty_cache()

    def capture(self, *inputs):
        self.inputs = [t.clone() for t in inputs]
        self.x = torch.zeros(1, stair.LENGTH, 14, device="cuda")
        self.i, self.j = [
            torch.zeros(1, dtype=torch.long, device="cuda") for _ in range(2)
        ]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.prefill()
                self.advance()
            self.graph, self.single = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.prefill()
            with torch.cuda.graph(self.single, stream=stream):
                self.advance()
        torch.cuda.current_stream().wait_stream(stream)

    def prefill(self):
        self.cache, self.residual = condition(
            self.net, self.align, self.teacher, *self.inputs
        )

    def advance(self):
        sigma, active = stair.clock(self.i, self.j, self.steps)
        v = stair.velocity(
            self.net, self.cache, self.x.to(torch.bfloat16), sigma, self.residual
        )
        self.x.copy_(stair.advance(self.x, v, active, self.steps))

    def __call__(self, x, cold, *inputs):
        if self.graph is None:
            self.capture(*inputs)
        for buf, t in zip(self.inputs, inputs, strict=True):
            buf.copy_(t)
        self.graph.replay()
        self.x.copy_(x)
        for i, j in stair.ticks(cold, self.steps):
            self.i.fill_(i)
            self.j.fill_(j)
            self.single.replay()
        return self.x.clone()


class Rolling:
    def __init__(self, cfg, weights, teacher, shared=None):
        self.model = Runtime(cfg, weights, teacher) if shared is None else shared.model
        self.text = Text() if shared is None else shared.text

    @torch.inference_mode()
    def reset(self, prompt):
        self.ctx = self.text(prompt)[None].to("cuda", torch.bfloat16)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            self.language = self.model.align.goals.instruction(self.ctx)
        self.discard()

    def discard(self):
        self.buffer = None

    @torch.inference_mode()
    def next(self, rgb, joints, step):
        cold = self.buffer is None
        self.euler_steps = self.model.steps * (stair.BLOCKS if cold else 1)
        z = encode_image(self.model.net, rgb)
        state = torch.as_tensor(
            self.model.codec.normalize(joints), device="cuda", dtype=torch.bfloat16
        )
        q = torch.as_tensor(joints, device="cuda", dtype=torch.float32)[None]
        n = stair.LENGTH if cold else stair.PERIOD
        noise = torch.randn(
            1, n, 14, generator=torch.Generator().manual_seed(step)
        ).cuda()
        x = stair.shift(self.buffer, noise)
        self.buffer = self.model(x, cold, z, q, state[None], self.ctx, self.language)
        self.latent = unpack(compact(z))
        out = self.model.codec.decode(self.buffer[0, : stair.PERIOD].cpu().numpy())
        if out.shape != (8, 14) or not np.isfinite(out).all():
            raise ValueError("Invalid rolling commands")
        return out, True
