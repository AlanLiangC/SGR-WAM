"""Full-parameter video/action flow matching with causal semantic conditioning."""

import torch
from nomoswam.semantic.rt_wam import DTYPE, Codec, backbone, prefill
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..feedback import stair
from .semantic import Semantic, masked


def noisy_actions(u, length, scheduler, steps, proportion):
    """Mix steady and cold rolling clocks with release-style synchronized clocks."""
    sigma, live = stair.sample_times(u, steps)
    rolling = torch.rand(len(u), 1, device=u.device) < proportion
    common = (
        scheduler.sample_training_t(len(u), u.device, torch.float32)[:, None] * 0.001
    )
    sigma = torch.where(rolling, sigma, common)
    live = live | ~rolling
    t = stair.expand(sigma)
    eps = torch.randn_like(u)
    valid = torch.arange(stair.LENGTH, device=u.device)[None, :] < length[:, None]
    noisy = torch.where(valid[:, :, None], torch.lerp(u, eps, t), eps)
    weights = scheduler.training_weight(sigma * 1000).clamp_min(0.1)
    w = stair.expand(weights * live).squeeze(-1) * valid
    return noisy.to(DTYPE), sigma, eps - u, w


def prepare_video(b, scheduler):
    z = b["video"]
    t = scheduler.sample_training_t(len(z), z.device, torch.float32)
    noise = torch.randn_like(z)
    valid = b["remaining"][:, None] > b["remaining"].new_tensor([16, 32])
    x = scheduler.add_noise(z, noise, t)
    x[:, :, 0] = z[:, :, 0]
    # Invalid or short clips never provide falsely static future targets.
    x[:, :, 1:] = torch.where(
        valid[:, None, :, None, None], x[:, :, 1:], noise[:, :, 1:]
    )
    target = noise[:, :, 1:].float() - z[:, :, 1:].float()
    return x, t, target, valid


def joint(core, video, tv, x, sigma, state, text, residual, action_hint, recompute):
    """Single MoT forward. Current-frame keys/values must see neither future nor controls."""
    mask = torch.ones(text.shape[:2], dtype=torch.bool, device=text.device)
    ctx, mask = core._append_proprio_to_context(text, mask, state)
    v, emb, vm, vc, vcm, vf, f, h, w, per = core.video_expert.prepare(
        x=video,
        timestep=tv.to(DTYPE),
        context=ctx,
        context_mask=mask,
        action=None,
        fuse_vae_embedding_in_latents=True,
    )
    if f != 3 or core.video_expert.video_attention_mask_mode != "first_frame_causal":
        raise ValueError(
            "Training requires a causal first frame plus two future latents"
        )
    # Ground-truth commands are exclusively a *future* video condition.
    future = v[:, per:] + action_hint.to(v.dtype).repeat_interleave(per, 1)
    v = torch.cat([v[:, :per], future], 1)
    a, _, am, ac, acm, af = core.action_expert.prepare(
        x, (sigma.flatten() * 1000).to(DTYPE), ctx, mask
    )
    a = a + residual.to(a.dtype)
    am = am.unflatten(0, (len(x), stair.BLOCKS)).repeat_interleave(stair.PERIOD, 1)
    attn = core._build_mot_attention_mask(v.shape[1], a.shape[1], per, v.device)
    args = (vf, af, vm, am, vc, vcm, ac, acm, attn)
    mot = core.mot
    if recompute and torch.is_grad_enabled():
        for j in range(mot.num_layers):
            inputs = (
                core.video_expert.blocks[j],
                core.action_expert.blocks[j],
                v,
                a,
                *args,
            )
            if j < recompute:
                v, a = checkpoint(
                    mot._forward_joint_layer,
                    *inputs,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                v, a = mot._forward_joint_layer(*inputs)
    else:
        v, a = mot.forward_joint_core(v, a, *args)
    return core.video_expert.post(v, emb, f, h, w), core.action_expert.post(a)


class Model(nn.Module):
    def __init__(self, device, config):
        super().__init__()
        self.config = config
        self.core = backbone(device)
        self.semantic = Semantic().to(device)
        self.motion = nn.Linear(
            16 * 14, self.core.video_expert.hidden_dim, bias=False
        ).to(device)
        nn.init.zeros_(self.motion.weight)
        self.codec = Codec()
        for key in ("state", "action"):
            scale, offset = getattr(self.codec, key)
            self.register_buffer(key + "_scale", torch.tensor(scale, device=device))
            self.register_buffer(key + "_offset", torch.tensor(offset, device=device))
        self.phase = "warm"
        self.configure("warm")

    def configure(self, phase):
        if phase not in ("warm", "action", "joint"):
            raise ValueError(phase)
        self.phase = phase
        self.core.eval()
        self.semantic.train()
        self.core.action_expert.requires_grad_(phase != "warm")
        self.core.video_expert.requires_grad_(phase == "joint")
        self.core.proprio_encoder.requires_grad_(phase == "joint")
        self.motion.requires_grad_(phase == "joint")
        if phase == "joint":
            self.core.mot.train()
            self.core.proprio_encoder.train()
        elif phase == "action":
            self.core.action_expert.train()
        return self

    def parts(self):
        return {
            "video": self.core.video_expert,
            "action": self.core.action_expert,
            "proprio": self.core.proprio_encoder,
            "semantic": self.semantic,
            "motion": self.motion,
        }

    def norm(self, x, key):
        return (
            x.float() * getattr(self, key + "_scale") + getattr(self, key + "_offset")
        ).clamp(-5, 5)

    def absolute(self, x):
        return (x.float() - self.action_offset) / self.action_scale

    def semantic_context(self, b, state):
        with torch.autocast(
            "cuda", dtype=DTYPE, enabled=state.is_cuda, cache_enabled=False
        ):
            p = self.semantic(
                b["video"][:, :, 0],
                b["q"],
                state,
                b["text"],
                b["language"],
                b["past"],
                b["past_q"],
                b["past_u"],
                b["has_past"],
            )
            # Limit corrections on intact states. A nonzero floor keeps the
            # spatial and goal residual trainable even away from contact.
            floor = self.config["gate_floor"]
            strength = floor + (1 - floor) * p["fail"].sigmoid()
            p["residual"] = p["residual"] * strength[:, None, None]
            return p

    def forward(self, b, *, proportion=None):
        c = self.config
        core = self.core
        q = self.norm(b["q"], "state").to(DTYPE)
        u = self.norm(b["u"], "action")
        p = self.semantic_context(b, q)
        mix = c["rolling_fraction"] if proportion is None else proportion
        x, sigma, target, w = noisy_actions(
            u, b["length"], core.train_action_scheduler, c["substeps"], mix
        )
        if self.phase == "joint":
            z, t, future, real = prepare_video(b, core.train_video_scheduler)
            hint = self.motion(u.reshape(len(u), 2, -1)) * real[:, :, None]
            vf, v = joint(
                core, z, t, x, sigma, q, b["text"], p["residual"], hint, c["recompute"]
            )
            err = (vf[:, :, 1:].float() - future).square().mean((1, 3, 4))
            weight = core.train_video_scheduler.training_weight(t).reshape(-1, 1)
            video = masked(err * weight, real)
        else:
            cache = prefill(core, b["video"][:, :, :1], q, b["text"])
            v = stair.velocity(core, cache, x, sigma, p["residual"])
            video = u.new_zeros(())
        # Use a per-example normalization for partially witnessed recovery chunks.
        fm = (v.float() - target).square().mean(-1)
        # Divide by the number of live commands, preserving the release's
        # noise-level weighting even when every token has the same time.
        action = (fm * w).sum(-1) / (w > 0).sum(-1).clamp_min(1)
        clean = x.float() - stair.expand(sigma) * v.float()
        # A clipped command cannot be decoded to the executed command. Keep
        # the release's flow targets, but do not attribute its physical effect
        # to an unreachable prediction at that saturation boundary.
        raw = b["u"][:, :8].float() * self.action_scale + self.action_offset
        representable = raw.abs().le(5).all((1, 2))
        with torch.autocast(
            "cuda", dtype=DTYPE, enabled=q.is_cuda, cache_enabled=False
        ):
            spatial, semantic, effect = self.semantic.supervised(
                p, b, self.absolute(clean), representable
            )
        loss = (
            action.mean()
            + c["video_weight"] * video
            + c["spatial_weight"] * spatial
            + c["semantic_weight"] * semantic
        )
        metrics = torch.stack(
            (
                loss,
                action.mean(),
                video,
                spatial,
                semantic,
                effect,
                (action * (b["kind"] == 2)).sum(),
                (b["kind"] == 2).sum(),
            )
        ).detach()
        return loss, metrics

    def paired(self, aux):
        with torch.autocast(
            "cuda", dtype=DTYPE, enabled=self.action_scale.is_cuda, cache_enabled=False
        ):
            loss, scores, choice, out = self.semantic.paired(**aux)
        return self.config["paired_weight"] * loss, scores, choice, out
