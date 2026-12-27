"""Self-contained actor, action-conditioned verifier, and short execution queue."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .language import embed
from .model import Config, WAM
from .observations import ACTION_DIM, observation, text

FORMAT = "sgr-independent-v1"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snapshot(net, meta, vectors, *, mode, step, data_hash):
    """Detach a complete CPU copy before training can update the next step."""
    if step < 1 or mode not in ("bc", "joint"):
        raise ValueError("Expected a completed training step and training mode")
    tensors = {
        k: v.detach().to("cpu", copy=True).contiguous()
        for k, v in net.state_dict().items()
    }
    tensors["instructions"] = vectors.cpu().contiguous()
    info = dict(
        format=FORMAT,
        config=asdict(net.cfg),
        stats=meta["stats"],
        sentences=meta["sentences"],
        tasks=meta["tasks"],
        holdout=meta["holdout"],
        text_model=meta["text_model"],
        objective=meta["objective"],
        parameters=net.counts(),
        mode=mode,
        step=int(step),
        data_hash=data_hash,
    )
    return info, tensors


def publish(directory, info, tensors):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    temp = directory / "weights.tmp"
    save_file(tensors, temp)
    info = dict(info, weights_sha256=digest(temp))
    manifest = directory / "policy.tmp"
    manifest.write_text(
        json.dumps(info, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    )
    temp.replace(directory / "policy.safetensors")
    manifest.replace(directory / "policy.json")
    return info


def export(directory, net, meta, vectors, *, mode, step, data_hash):
    return publish(
        directory,
        *snapshot(net, meta, vectors, mode=mode, step=step, data_hash=data_hash),
    )


class Bundle:
    def __init__(self, directory, device=None):
        directory = Path(directory)
        info = json.loads((directory / "policy.json").read_text())
        weights = directory / "policy.safetensors"
        if (
            info["format"] != FORMAT
            or info["mode"] not in ("bc", "joint")
            or info["step"] < 1
            or digest(weights) != info["weights_sha256"]
        ):
            raise ValueError("Incomplete or incompatible independent WAM checkpoint")
        self.info = info
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.net = WAM(Config(**info["config"]), info["stats"])
        state = load_file(weights)
        embeddings = state.pop("instructions")
        if embeddings.shape != (len(info["sentences"]), self.net.cfg.text_dim):
            raise ValueError("Instruction cache and model dimensions disagree")
        self.texts = dict(zip(info["sentences"], embeddings, strict=True))
        self.net.load_state_dict(state)
        self.net.to(self.device).requires_grad_(False).eval()

    def vector(self, instruction):
        sentence = text(instruction)
        if sentence not in self.texts:
            # A new paraphrase is encoded once. No task-name lookup or approximation.
            vector = embed([sentence], self.info["text_model"], self.device)[0]
            if vector.numel() != self.net.cfg.text_dim:
                raise ValueError("Different text encoder from training")
            self.texts[sentence] = vector
        return self.texts[sentence].to(self.device)


class Policy:
    """One instance per environment. No access to simulator predicates or a task id."""

    def __init__(
        self,
        bundle,
        mode="rank",
        *,
        candidates=4,
        replan=6,
        steps=6,
        seed=0,
        noise_scale=None,
    ):
        self.bundle, self.mode = bundle, mode
        self.horizon = bundle.net.cfg.horizon
        if mode not in ("rank", "first") or (
            mode == "rank" and bundle.info["mode"] != "joint"
        ):
            raise ValueError(
                "Ranking requires a trained semantic head. Use first for the BC baseline"
            )
        if not 1 <= replan <= self.horizon or candidates < 1 or steps < 1:
            raise ValueError(
                "Expected 1 <= replan <= horizon and positive candidates and steps"
            )
        self.candidates, self.replan, self.steps = candidates, replan, steps
        self.noise_scale = (
            bundle.info.get("noise_scale", 1.0) if noise_scale is None else noise_scale
        )
        if not np.isfinite(self.noise_scale) or self.noise_scale <= 0:
            raise ValueError("Expected a positive sampling noise scale")
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.tick = 0
        self.plan = None
        self.instruction = None

    @torch.inference_mode()
    def propose(self, rgb, q, sentence):
        net, device = self.bundle.net, self.bundle.device
        vector = self.bundle.vector(sentence)
        state = torch.as_tensor(q[None], device=device)
        context = net.encode(
            torch.as_tensor(rgb[None], device=device), state, vector[None]
        )
        noise = torch.randn(
            1, self.candidates, self.horizon, ACTION_DIM, generator=self.generator
        )
        actions = net.propose(
            context, state, noise.to(device) * self.noise_scale, steps=self.steps
        )
        scores = []
        if self.bundle.info["mode"] == "joint":
            scores = net.logits(context, state, actions).sigmoid()[0].tolist()
        chosen = int(np.argmax(scores)) if self.mode == "rank" else 0
        if not torch.isfinite(actions).all() or not np.isfinite(scores).all():
            raise RuntimeError("Non-finite proposal or outcome score")
        event = dict(
            step=self.tick,
            selected=chosen,
            scores=scores,
            mode=self.mode,
            horizon=self.horizon,
            execute=self.replan,
            candidates=self.candidates,
            noise_scale=self.noise_scale,
        )
        return actions[0, chosen].cpu().numpy(), event

    def act(self, obs):
        instruction = text(obs["instruction"])
        event = None
        if (
            self.plan is None
            or instruction != self.instruction
            or self.offset == self.replan
        ):
            self.plan, event = self.propose(*observation(obs))
            self.instruction = instruction
            self.offset = 0
        command = self.plan[self.offset].copy()
        self.tick += 1
        self.offset += 1
        return command, event
