"""Use exactly the frozen camera/text preprocessing and learned gating of the large policy."""

import json
import hashlib
import time

import torch
from safetensors.torch import load_file

from .model import LargeWAM, Config
from .vision import load_encoder, encode, compact, unpack
from ..flow import RollingBuffer
from ..language import embed


class Policy:
    def __init__(self, folder):
        self.info = json.loads((folder / "policy.json").read_text())
        weight = folder / "policy.safetensors"
        with weight.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if (
            self.info["format"] != "sgr-rt50-v1"
            or self.info["weights_sha256"] != digest
        ):
            raise ValueError("Invalid full-release SGR-WAM checkpoint")
        self.net = LargeWAM(Config(**self.info["config"]), self.info["stats"])
        self.net.load_state_dict(load_file(weight))
        self.net.eval().requires_grad_(False).to("cuda")
        self.encoder = load_encoder("cuda")
        self.prompts = {}
        self.pooled = {}

    @torch.inference_mode()
    def reset(self, sentence):
        sentence = " ".join(sentence.split())
        if not sentence:
            raise ValueError("Missing language instruction")
        if sentence not in self.prompts:
            tokens = embed([sentence], device="cuda").to(
                device="cuda", dtype=torch.bfloat16
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                self.prompts[sentence] = self.net.instruction(tokens).goals[0]
            self.pooled[sentence] = (
                32 * torch.nn.functional.normalize(tokens.float().sum(1), dim=1)
            ).bfloat16()
            torch.cuda.empty_cache()
        self.goals = self.prompts[sentence]
        self.caption = self.pooled[sentence]
        self.slot = 0
        self.flow = RollingBuffer(
            self.net,
            torch.Generator(device="cuda").manual_seed(0),
            self.info["noise_scale"],
        )
        self.step = 0
        return self.info["weights_sha256"]

    @torch.inference_mode()
    def propose(self, rgb, joints):
        begin = time.perf_counter()
        z = unpack(compact(encode(self.encoder, [rgb])))
        q = torch.as_tensor(joints, device="cuda", dtype=torch.float32).reshape(1, 14)
        return self.act(z, q, begin)

    def act(self, z, q, begin):
        net = self.net
        old = self.slot
        with torch.autocast("cuda", dtype=torch.bfloat16):
            g = self.goals[old : old + 1]
            obs = net.bottleneck(z, g)
            p = self.condition(net.progress(obs, g).sigmoid())
            self.slot = min(old + int(p.item() > net.cfg.threshold), net.cfg.slots - 1)
            ctx = net.context(obs, self.goals[self.slot : self.slot + 1], q, p)
            cmd = net.decode(q, self.flow.update(ctx, q))
            after = net.future(obs, g, net.normalize(q, cmd))
            forecast = net.progress(after, g).sigmoid()
        if not torch.isfinite(cmd).all() or not torch.isfinite(p + forecast).all():
            raise ValueError("Invalid live prediction")
        result = dict(
            step=self.step,
            query=old,
            slot=self.slot,
            gate=float(p.item()),
            forecast=float(forecast.item()),
            advanced=old != self.slot,
            euler_steps=self.flow.steps,
            latency_ms=1000 * (time.perf_counter() - begin),
        )
        self.step += net.cfg.period
        return cmd[0].cpu().numpy(), result

    def condition(self, p):
        return p


def serve(channel, path):
    if json.loads((path / "policy.json").read_text())["format"] == "sgr-rt50-v2":
        from ..transfer.policy import TransferPolicy

        policy = TransferPolicy(path)
    else:
        policy = Policy(path)
    try:
        while True:
            data = channel.recv()
            if data is None:
                return
            channel.send(
                policy.reset(data) if isinstance(data, str) else policy.propose(*data)
            )
    finally:
        channel.close()
