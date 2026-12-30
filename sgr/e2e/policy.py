"""The simulator interface accepts one instruction, then exactly three images and q."""

import time
from pathlib import Path

import numpy as np
import torch
from nomoswam.semantic.rt_wam import DTYPE, prefill, velocity

from ..feedback import stair
from ..feedback.centering import center
from ..feedback.completion import WINDOW, Completion, choose, stalled
from ..feedback.foundation import Text
from ..feedback.language import pooled
from ..feedback.native import eligible, parameters
from ..feedback.rolling import denoise, encode_image


def uniform_velocity(core, cache, x, t, residual):
    """Match FastWAM's one time embedding per sample for a common clock.

    Expanding the time MLP batch to four equal rows can change the BF16
    GEMM kernel and accumulate errors over the ten integration steps.
    """
    ctx, mask, k, v, attn = cache
    expert = core.action_expert
    tokens, _, mod, text, cm, freqs = expert.prepare(x, t, ctx, mask)
    out = core.mot.forward_action_with_video_cache_tensor(
        action_tokens=tokens + residual.to(tokens.dtype),
        action_freqs=freqs,
        action_t_mod=mod,
        action_context=text,
        action_context_mask=cm,
        video_cache_k=k,
        video_cache_v=v,
        action_attention_mask=attn,
    )
    return expert.post(out)


def uniform(core, cache, x, residual=None):
    times, deltas = core.infer_action_scheduler.build_inference_schedule(
        num_inference_steps=10, device=x.device, dtype=DTYPE
    )
    x = x.to(DTYPE)
    for t, dt in zip(times, deltas, strict=True):
        if residual is None:
            v = velocity(core, cache, x, t.expand(len(x)))
        else:
            v = uniform_velocity(core, cache, x, t.expand(len(x)), residual)
        x = x + v * dt
    return x.float()


def noise(device, step, n):
    generator = torch.Generator().manual_seed(step)
    return torch.randn(1, n, 14, generator=generator).to(device)


class Policy:
    """One model, resettable per rollout. No scene or judge lookup."""

    def __init__(self, model, mode, signature, *, text=None):
        if mode not in (
            "release",
            "rolling",
            "common",
            "guarded",
            "guarded_release",
            "no_semantic",
        ):
            raise ValueError(mode)
        self.model = model.eval()
        self.core = model.core
        self.device = self.core.device
        self.mode = mode
        self.signature = signature
        self.language = Text() if text is None else text
        self.rolling = mode in ("rolling", "no_semantic")
        self.guarded = mode in ("guarded", "guarded_release")
        if self.guarded:
            from ..feedback.anchor import Anchor

            self.anchor = Anchor(
                Path("runs/spatial"), Path("runs/branch"), str(self.device)
            )
            self.bank = Completion()
            self.gate, self.bias = parameters(Path("runs/centering"))
        self.t = None

    def reset(self, prompt):
        self.text = self.language(prompt)[None].to(self.device, DTYPE)
        self.mean = pooled(self.text).to(DTYPE)
        self.history = []
        self.state = None
        self.pending = None
        self.previous = None
        self.repair = None
        self.t = 0
        return self.signature

    def context(self, z, state, q):
        if self.previous is None:
            past = (z, q, q[:, None].expand(-1, 8, -1))
        else:
            past = self.previous
        b = {
            "video": z[:, :, None],
            "q": q,
            "text": self.text,
            "language": self.mean,
            "past": past[0],
            "past_q": past[1],
            "past_u": past[2],
            "has_past": torch.full(
                (1,), self.previous is not None, device=z.device, dtype=torch.bool
            ),
        }
        return self.model.semantic_context(b, state)

    def proposal(self, z, state, q, event):
        cache = prefill(self.core, z[:, :, None], state, self.text)
        extra = None
        if self.mode not in ("release", "guarded_release", "no_semantic"):
            sem = self.context(z, state, q)
            extra = sem["residual"]
            event["risk"] = float(sem["fail"].sigmoid())
        if self.rolling:
            steps = self.model.config["substeps"]
            cold = self.state is None
            x = stair.shift(self.state, noise(self.device, self.t, 32 if cold else 8))
            self.state = denoise(self.core, (cache, extra), x, steps, cold)
            x = self.state[:, :8]
            event["euler_steps"] = steps * (4 if cold else 1)
        else:
            x = uniform(self.core, cache, noise(self.device, self.t, 32), extra)[:, :24]
            event["euler_steps"] = 10
        commands = self.model.codec.decode(x[0].float().cpu().numpy())
        if not np.isfinite(commands).all():
            raise FloatingPointError("Invalid action prediction")
        return commands

    def guard(self, z, joints, block, event):
        # This explicitly labelled control uses the earlier spatial calibration
        # and one bounded stall recovery. It is excluded from pure neural scores.
        if self.t == 0:
            # The archived intent decoder accepts one unbatched T5 sequence.
            info, _ = self.anchor(self.text[0], z, joints)
            self.skill = info["inferred"]
            self.after = self.bank.due[self.skill]
            event["support"] = info["support"]
            if eligible(self.pending, info["support"], self.gate):
                self.pending = center(self.pending, self.bias)
                block = self.pending[:8]
                event["corrected"] = True
        if self.t >= self.after and not self.t % 24 and self.repair is None:
            history = np.concatenate(self.history)
            if stalled(history, self.after) == self.t:
                self.repair_kind, self.repair = choose(
                    self.bank, self.skill, history, self.bias
                )
                self.at = self.t
                event["retry"] = True
        if self.repair is not None and self.t - self.at < WINDOW:
            i = self.t - self.at
            block = self.repair[i : i + 8]
            event["repair"] = self.repair_kind
        return block

    @torch.inference_mode()
    def __call__(self, msg):
        if isinstance(msg, str):
            return self.reset(msg)
        if self.t is None:
            raise ValueError("A new episode needs an instruction")
        rgb, joints = msg
        if len(rgb) != 3 or joints.shape != (14,) or not np.isfinite(joints).all():
            raise ValueError("Invalid policy observation")
        start = time.monotonic()
        fresh = self.pending is None
        event = {"step": self.t, "retry": False, "proposed": fresh, "euler_steps": 0}
        if fresh or self.mode != "release":
            z = encode_image(self.core, rgb)
            q = torch.as_tensor(joints, dtype=torch.float32, device=self.device)[None]
        if fresh:
            state = torch.as_tensor(
                self.model.codec.normalize(joints), device=self.device, dtype=DTYPE
            )[None]
            self.pending = self.proposal(z, state, q, event)
        block = self.pending[:8]
        if self.guarded:
            block = self.guard(z, joints, block, event)
            self.history.append(block.copy())
        self.pending = self.pending[8:] if len(self.pending) > 8 else None
        u = np.ascontiguousarray(block, dtype=np.float32)
        if self.mode != "release":
            self.previous = z, q, torch.from_numpy(u).to(self.device)[None]
        event["latency_ms"] = 1000 * (time.monotonic() - start)
        self.t += 8
        return u, event


def check_policy(model):
    """Use an archived calibration input to test clocks and state reset, never score it."""
    from . import read

    root = Path("runs/generation/scenes/generation/grab_roller/1280000")
    prompt = read(root / "scene.json")["instruction"]
    obs = np.load(root / "rgb.npy"), np.load(root / "initial.npz")["q"]
    act = Policy(model, "release", "preflight")
    outputs = {}
    act(prompt)
    outputs["release"] = np.concatenate([act(obs)[0] for _ in range(3)])
    for mode in ("common", "no_semantic", "rolling"):
        act = Policy(model, mode, "preflight", text=act.language)
        act(prompt)
        actions = [act(obs)[0] for _ in range(3)]
        outputs[mode] = np.concatenate(actions)
    act(prompt)
    repeat, _ = act(obs)
    if not np.array_equal(repeat, outputs["rolling"][:8]):
        raise ValueError("Persistent action history after reset")
    if not np.array_equal(outputs["no_semantic"], outputs["rolling"]):
        raise ValueError("Zero-initialized residual changed the rolling controller")
    guard = Policy(model, "guarded", "preflight", text=act.language)
    guard(prompt)
    recorded = [guard(obs) for _ in range(3)]
    guarded = np.concatenate([entry[0] for entry in recorded])
    trigger = recorded[0][1].get("corrected", False)
    expected = center(outputs["common"], guard.bias) if trigger else outputs["common"]
    if not np.array_equal(guarded, expected):
        raise ValueError("The guarded control changed unexpected commands")
    original = Policy(model, "guarded_release", "preflight", text=act.language)
    original(prompt)
    reference = np.concatenate([original(obs)[0] for _ in range(3)])
    if not np.array_equal(guarded, reference):
        raise ValueError(
            f"Guarded controllers differ at initialization: {np.abs(guarded - reference).max()}"
        )
    # Exercise the backup command generator on a synthetic stall, outside of
    # scoring. The 72-step recovery must never exceed the episode limit.
    stale = np.repeat(obs[1][None], guard.after, axis=0)
    if stalled(stale, guard.after) != guard.after:
        raise ValueError("Failed to detect motion stall")
    kind, repair = choose(guard.bank, guard.skill, stale, guard.bias)
    if repair.shape != (WINDOW, 14) or not np.isfinite(repair).all():
        raise ValueError("Invalid explicit recovery")
    diff = np.abs(outputs["release"] - outputs["common"])
    if not np.array_equal(outputs["release"], outputs["common"]):
        raise ValueError(f"Changed uniform rollout at initialization: {diff.max()}")
    return {
        "uniform_max": float(diff.max()),
        "rolling_vs_release_mae": float(
            np.abs(outputs["rolling"] - outputs["release"]).mean()
        ),
        "repeatable": True,
        "ablation_agrees": True,
        "guarded": {
            "corrected": bool(trigger),
            "recovery": kind,
            "anchor": guard.anchor.signature,
        },
    }
