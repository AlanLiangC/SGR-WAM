"""Acceptance tests on real images, action labels, full precision optimizer and BF16 model."""

from pathlib import Path

import numpy as np
import torch
from nomoswam.semantic.rt_wam import DTYPE, prefill, velocity

from ..e2e.checks import require
from ..e2e.decision import command_loss, preference
from ..e2e.policy import noise, uniform_velocity
from ..feedback import stair
from . import flow
from .network import cached_velocity, joint
from .policy import Policy, advance, decide, fork_inputs


def inputs(model, b):
    state = model.norm(b["q"], "state").to(DTYPE)
    p = model.semantic_context(b, state)
    u = model.norm(b["u"], "action")
    ids = (torch.arange(len(u), device=u.device) * 3) % 10
    s = model.solver.training_clock(ids)
    x, tau, target, valid = flow.mix(u, b["length"], s, torch.randn_like(u))
    real = b["remaining"][:, None] > b["remaining"].new_tensor([16, 32])
    time = state.new_full((len(u),), 700)
    return state, p, u, x, s, tau, target, valid, real, time


@torch.no_grad()
def parity(model, b):
    model.eval()
    core = model.core
    q, p, u, x, s, _, _, valid, real, tv = inputs(model, b)
    z, text, r = b["video"], b["text"], p["residual"]
    hint = model.motion(u.reshape(len(u), 2, -1))
    require(
        not r.count_nonzero() and not hint.count_nonzero(), "Nonzero initial residual"
    )
    require(not valid.all() and valid.any() and real.any(), "Missing ragged examples")
    base = core._build_mot_attention_mask(360, 32, 120, q.device)
    require(
        not base[:120, 120:].any() and not base[360:, 120:360].any(),
        "Noncausal attention",
    )
    cache = prefill(core, z[:, :, :1], q, text)
    short = (*cache[:-1], flow.attention(cache[-1], valid))
    # Measure the original model's own BF16 joint vs. prefill discrepancy.
    times = torch.full((len(x),), 500, device=q.device, dtype=DTYPE)
    ref = velocity(core, cache, x, times)
    ref_v, ref_a = core._joint_denoise_core(
        z, x, tv, times, cache[0], cache[1], base, True
    )
    same_sigma = (times[:, None].float() / 1000).expand(-1, s.shape[1])
    match = cached_velocity(core, cache, x, same_sigma, r)
    full_v, full_a = joint(
        core,
        z,
        tv,
        x,
        same_sigma,
        q,
        text,
        r,
        hint,
        torch.ones_like(valid),
        torch.ones_like(real),
    )
    torch.testing.assert_close(match, ref, atol=0.005, rtol=0.01)
    torch.testing.assert_close(full_v, ref_v, atol=0.005, rtol=0.01)
    torch.testing.assert_close(full_a, ref_a, atol=0.005, rtol=0.01)
    ref_mae = (ref_a.float() - ref.float()).abs().mean()
    speed = cached_velocity(core, short, x, s, r)
    normal_v, normal_a = joint(core, z, tv, x, s, q, text, r, hint, valid, real)
    gap = (speed.float() - normal_a.float()).abs()
    require(
        gap.mean() <= 2 * ref_mae + 0.001 and gap.max() <= 0.125,
        "Unexpected joint vs. cache discrepancy",
    )
    invalid = torch.where(valid[..., None], x, torch.randn_like(x))
    changed = z.clone()
    changed[:, :, 1:] = torch.randn_like(changed[:, :, 1:])
    test_v, test_a = joint(
        core, changed, tv, invalid, s, q, text, r, torch.randn_like(hint), valid, real
    )
    require(
        torch.equal(normal_a[valid], test_a[valid]),
        "Future or padding leaked to actions",
    )
    require(
        torch.equal(normal_v[:, :, 0], test_v[:, :, 0]), "Current tokens see the future"
    )
    require(
        not torch.equal(normal_v[:, :, 1:], test_v[:, :, 1:]), "Invalid perturbation"
    )
    changed_speed = cached_velocity(core, short, invalid, s, r)
    require(
        torch.equal(speed[valid], changed_speed[valid]),
        "Padding leaked through prefill",
    )
    require(
        not torch.equal(speed, cached_velocity(core, short, x, 1 - s, r)),
        "Ignored clock",
    )
    altered = dict(
        b,
        u=torch.randn_like(u),
        goals=torch.randn_like(b["goals"]),
        video=changed,
        uv=torch.randn_like(b["uv"]),
    )
    for k, v in model.semantic_context(altered, q).items():
        require(torch.equal(p[k], v), f"Target leaks to {k}")
    return {
        "base_joint_vs_cache_mae": float(ref_mae),
        "joint_vs_cache_mae": float(gap.mean()),
        "joint_vs_cache_max": float(gap.max()),
        "clock": model.solver.grid.tolist(),
        "equal_clock_vs_release_max": float((match - ref).abs().max()),
        "causal": True,
        "padding_isolated": True,
    }


def paths(model, b):
    model.configure("joint")
    core = model.core
    q, p, u, x, s, tau, target, valid, real, t = inputs(model, b)
    z = b["video"].detach().requires_grad_()
    hint = torch.randn(
        len(q), 2, core.video_expert.hidden_dim, device=q.device, requires_grad=True
    )
    _, v = joint(
        core,
        z,
        t,
        x,
        s,
        q,
        b["text"],
        p["residual"],
        hint,
        valid,
        real,
        model.config["recompute"],
    )
    prediction = model.absolute(x.float() - tau * v.float())
    with torch.autocast("cuda", dtype=DTYPE, cache_enabled=False):
        _, _, effect = model.semantic.supervised(p, b, prediction)
    head = core.action_expert.head.weight
    effect_grad = torch.autograd.grad(effect, head, retain_graph=True)[0]
    dz, dy, dv, dq, ds = torch.autograd.grad(
        flow.error(v, target, valid).mean(),
        (
            z,
            hint,
            core.video_expert.patch_embedding.weight,
            core.proprio_encoder.weight,
            model.semantic.goals.inject[-1].weight,
        ),
    )
    require(
        not dz[:, :, 1:].count_nonzero() and not dy.count_nonzero(),
        "Future frames or action hints affect command gradients",
    )
    return norms(
        action_to_video=dv,
        action_to_proprio=dq,
        action_to_semantic=ds,
        effect_to_action=effect_grad,
        action_to_current=dz[:, :, 0],
    )


def norms(**grads):
    values = {k: float(v.float().norm()) for k, v in grads.items()}
    require(
        all(0 < v < float("inf") for v in values.values()), f"Broken paths: {values}"
    )
    return values


def decision_paths(model, data):
    model.configure("joint")
    outcomes = data.resets["train/choice"]["outcomes"]
    ids = (
        (outcomes == torch.tensor([[True, False], [False, True]]))
        .all((1, 2))
        .nonzero()
        .flatten()
    )
    ids = ids[(2 * data.rank + torch.arange(2)) % len(ids)]
    c = data.pairs("train", "choice", ids, model.core.device)
    with torch.no_grad():
        x = torch.stack([c["nominal"], c["correction"]], 1).flatten(0, 1)
        a, y = preference(model, c, model.norm(x, "action"))
        torch.testing.assert_close(a, y)
        same = dict(c, z=c["intact"])
        b, eps = fork_inputs(same, data.tracks)
        for v in (eps, *b.values()):
            require(torch.equal(v[::2], v[1::2]), "Pair context differs")
        equal = decide(model, same, data.tracks)
        require(
            torch.equal(equal[::2], equal[1::2]),
            "Different commands for identical images",
        )
    # No labels are needed to generate either command.
    observed = {
        k: c[k] for k in ("first", "ticks", "text", "language", "q", "z", "intact")
    }
    pred = decide(model, observed, data.tracks)
    require(not torch.equal(pred[::2], pred[1::2]), "Policy ignored changed images")
    loss = command_loss(model, c, pred)
    gradients = torch.autograd.grad(
        loss,
        (model.core.action_expert.head.weight, model.semantic.goals.inject[-1].weight),
    )
    return norms(decision_to_action=gradients[0], decision_to_semantic=gradients[1])


def compare_react(model, cache, r, q, fresh, previous):
    # Independent K=4 queue with hold warm-up. The first three predictions
    # are discarded. Never use the legacy masked cold ticks.
    levels = fresh.new_tensor([[0.25, 0.5, 0.75, 1.0]])
    prefix = noise(q.device, model.config["seed"], 24)
    if previous is None:
        hold = model.norm(q, "action")[:, None, :]
        x = torch.cat((prefix, fresh[:, :8]), 1)
        x = (1 - stair.expand(levels)) * hold + stair.expand(levels) * x
        tails = fresh[:, 8:].split(8, dim=1)
    else:
        x = torch.cat((previous[:, 8:], fresh[:, -8:]), 1)
        tails = ()
    for i in range(len(tails) + 1):
        if i:
            x = torch.cat((x[:, 8:], tails[i - 1]), 1)
        v = stair.velocity(model.core, cache, x.to(DTYPE), levels, r)
        x = x - v.float() * 0.25
    return x


@torch.no_grad()
def reference(model, b):
    """Compare all buffer entries at B=1, including the upstream affine reconstruction."""
    model.eval()
    dev = model.core.device
    buf = expected = None
    is_of = model.config["architecture"] == "oneflow"
    if is_of:
        from oneflow_policy.backends.fastwam import BackendConfig, StreamingSampler
        from ..oneflow import expand_cache

        sampler = StreamingSampler(
            BackendConfig(
                steps=10,
                advance=8,
                active_horizon=32,
                active_dim=14,
                expected_model_dtype="bfloat16",
                protocol="robotwin50",
            )
        )
    for i in range(4):
        q = b["q"][i : i + 1]
        cache = prefill(
            model.core,
            b["video"][i : i + 1, :, :1],
            model.norm(q, "state").to(DTYPE),
            b["text"][i : i + 1],
        )
        r = 0.01 * torch.randn(
            1, 32, model.core.action_expert.hidden_dim, device=dev, dtype=DTYPE
        )
        fresh = noise(dev, 8 * i, 32)
        buf = advance(model, cache, r, buf, fresh, q)
        if is_of:

            def fn(x, t, cache=cache, r=r):
                return uniform_velocity(
                    model.core,
                    expand_cache(cache, len(x)),
                    x.to(DTYPE),
                    t.to(DTYPE),
                    r.expand(len(x), -1, -1),
                )

            s = model.solver
            sampler.sample(fresh.to(DTYPE), s.times, s.deltas, fn, s.scheduler)
            expected = sampler.history.transpose(0, 1)
        else:
            expected = compare_react(model, cache, r, q, fresh, expected)
        require(torch.equal(buf, expected), f"Transition differs at tick {i}")
    return {
        "ticks": 4,
        "buffer_exact": True,
        "reference": "upstream" if is_of else "hold_queue",
    }


@torch.inference_mode()
def reset(model, b):
    root = Path("runs/generation/scenes/generation/grab_roller/1280000")
    obs = np.load(root / "rgb.npy"), np.load(root / "initial.npz")["q"]
    policy = Policy(model, "preflight", text=lambda _: b["text"][0])
    out = []
    for _ in range(2):
        policy("probe")
        require(
            policy.state is None and policy.previous is None,
            "Stale action or semantic cache",
        )
        out.append(np.stack([policy(obs)[0] for _ in range(3)]))
    require(np.array_equal(*out), "Different commands following reset")
    return True
