"""Two end-to-end objectives. Shared initialization and causal SGR, disjoint clocks."""

import torch
from nomoswam.semantic.rt_wam import DTYPE, prefill
from torch.utils.checkpoint import checkpoint

from ..e2e.network import Model as Backbone
from ..e2e.network import prepare_video
from ..e2e.policy import uniform_velocity
from ..e2e.semantic import masked
from ..feedback import stair
from . import flow
from .solver import solver


def cached_velocity(core, cache, x, sigma, residual):
    if sigma.shape == (len(x), 1):
        return uniform_velocity(
            core, cache, x, (sigma[:, 0] * 1000).to(DTYPE), residual
        )
    return stair.velocity(core, cache, x, sigma, residual)


def joint(
    core, video, tv, x, sigma, state, text, residual, hint, valid, real, recompute=0
):
    """Exact release time MLP for the scalar expert, per-token AdaLN for REACT."""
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
        raise ValueError("Need one causally isolated current frame")
    future = v[:, per:] + hint.to(v.dtype).repeat_interleave(per, 1)
    v = torch.cat([v[:, :per], future], 1)
    a, _, am, ac, acm, af = core.action_expert.prepare(
        x, (sigma.flatten() * 1000).to(DTYPE), ctx, mask
    )
    a = a + residual.to(a.dtype)
    if sigma.shape[1] == stair.BLOCKS:
        am = am.unflatten(0, (len(x), stair.BLOCKS)).repeat_interleave(stair.PERIOD, 1)
    elif sigma.shape != (len(x), 1):
        raise ValueError("Unknown clock")
    base = core._build_mot_attention_mask(v.size(1), a.size(1), per, v.device)
    attn = flow.attention(base, valid, real)
    args = vf, af, vm, am, vc, vcm, ac, acm, attn
    mot = core.mot
    if recompute and torch.is_grad_enabled():
        for j, (vb, ab) in enumerate(
            zip(core.video_expert.blocks, core.action_expert.blocks, strict=True)
        ):
            inputs = (vb, ab, v, a, *args)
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


class Model(Backbone):
    def __init__(self, device, config):
        super().__init__(device, config)
        self.solver = solver(config, self.core)

    def forward(self, b):
        c, core = self.config, self.core
        q = self.norm(b["q"], "state").to(DTYPE)
        u = self.norm(b["u"], "action")
        p = self.semantic_context(b, q)
        # Draw the same random tensors for each architecture, even though REACT
        # ignores the index. Video corruption and action noise stay paired.
        ids = torch.randint(10, (len(q),), device=q.device)
        sigma = self.solver.training_clock(ids)
        x, tau, target, valid = flow.mix(u, b["length"], sigma, torch.randn_like(u))
        if self.phase == "joint":
            z, t, future, real = prepare_video(b, core.train_video_scheduler)
            hint = self.motion(u.reshape(len(u), 2, -1)) * real[:, :, None]
            vf, v = joint(
                core,
                z,
                t,
                x,
                sigma,
                q,
                b["text"],
                p["residual"],
                hint,
                valid,
                real,
                c["recompute"],
            )
            err = (vf[:, :, 1:].float() - future).square().mean((1, 3, 4))
            weight = core.train_video_scheduler.training_weight(t).reshape(-1, 1)
            video = masked(err * weight, real)
        else:
            cache = prefill(core, b["video"][:, :, :1], q, b["text"])
            cache = (*cache[:-1], flow.attention(cache[-1], valid))
            v = cached_velocity(core, cache, x, sigma, p["residual"])
            video = u.new_zeros(())
        action = flow.error(v, target, valid)
        clean = x.float() - tau * v.float()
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
        retry = b["kind"] == 2
        metrics = torch.stack(
            (
                loss,
                action.mean(),
                video,
                spatial,
                semantic,
                effect,
                (action * retry).sum(),
                retry.sum(),
            )
        ).detach()
        return loss, metrics
