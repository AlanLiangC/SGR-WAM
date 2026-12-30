"""Acceptance tests against released FastWAM, on actual cached training examples."""

import time

import torch
from nomoswam.semantic.rt_wam import DTYPE, prefill, velocity

from ..feedback import stair
from . import RUN, read, write
from .data import Data, cat
from .decision import context, decision_loss, preference
from .network import Model, joint, noisy_actions
from .sim import CONF


def require(condition, reason):
    if not bool(condition):
        raise ValueError(reason)


def count(model):
    return {
        k: sum(p.numel() for p in mod.parameters()) for k, mod in model.parts().items()
    }


@torch.no_grad()
def compatibility(model, b):
    model.eval()
    core = model.core
    q = model.norm(b["q"], "state").to(DTYPE)
    text = b["text"]
    p = model.semantic_context(b, q)
    require(
        p["residual"].count_nonzero() == 0,
        "Action injection is nonzero at initialization",
    )
    require(
        model.motion.weight.count_nonzero() == 0,
        "Video injection is nonzero at initialization",
    )
    z = b["video"]
    x = torch.randn((len(q), 32, 14), device=q.device, dtype=DTYPE)
    cache = prefill(core, z[:, :, :1], q, text)
    sigma = torch.full((len(q), 4), 0.625, device=q.device)
    a = velocity(core, cache, x, (sigma[:, 0] * 1000).to(DTYPE))
    aa = stair.velocity(core, cache, x, sigma, p["residual"])
    maximum = float((aa - a).abs().max())
    torch.testing.assert_close(aa, a, atol=0.005, rtol=0.01)
    vtime = q.new_full((len(q),), 700)
    hint = model.motion(model.norm(b["u"], "action").reshape(len(x), 2, -1))
    vf, u = joint(core, z, vtime, x, sigma, q, text, p["residual"], hint, 0)
    m = core._build_mot_attention_mask(360, 32, 120, q.device)
    require(
        not m[:120, 120:].any() and not m[360:, 120:360].any(),
        "Future visible to action",
    )
    ref0, ref1 = core._joint_denoise_core(
        z, x, vtime, (sigma[:, 0] * 1000).to(DTYPE), cache[0], cache[1], m, True
    )
    torch.testing.assert_close(ref0, vf, atol=0.005, rtol=0.01)
    torch.testing.assert_close(ref1, u, atol=0.005, rtol=0.01)
    # In this comparison only the time/varying motion branch and future pixels
    # change, with the exact same input shape and numerical kernels.
    modified = z.clone()
    modified[:, :, 1:] = torch.randn_like(modified[:, :, 1:])
    second, new_u = joint(
        core,
        modified,
        vtime,
        x,
        sigma,
        q,
        text,
        p["residual"],
        torch.randn_like(hint),
        0,
    )
    require(torch.equal(u, new_u), "Video targets leaked into the action stream")
    require(
        not torch.equal(vf[:, :, 1:], second[:, :, 1:]),
        "Video model ignores changed targets",
    )
    require(
        torch.equal(vf[:, :, :1], second[:, :, :1]),
        "Future changed the observation tokens",
    )
    stagger = sigma.clone()
    stagger[:, 1] = 0.25
    change = stair.velocity(core, cache, x, stagger, p["residual"])
    require(not torch.equal(change, aa), "Block clocks are ignored")
    # History-free reset inputs must produce the same semantic features for any
    # hidden or padded history and any labels. Perturb a valid history separately.
    absent = dict(b, has_past=torch.zeros_like(b["has_past"]))
    first = model.semantic_context(absent, q)
    altered = dict(
        absent,
        past=torch.randn_like(b["past"]),
        past_q=torch.randn_like(b["past_q"]),
        past_u=torch.randn_like(b["past_u"]),
        video=modified,
        goals=torch.randn_like(b["goals"]),
        u=torch.randn_like(b["u"]),
        uv=torch.randn_like(b["uv"]),
    )
    other = model.semantic_context(altered, q)
    for key in first:
        require(
            torch.equal(first[key], other[key]),
            f"Unavailable information leaked into {key}",
        )
    observed = model.semantic_context(
        dict(altered, has_past=torch.ones_like(b["has_past"])), q
    )
    require(
        not torch.equal(observed["goal"], other["goal"]),
        "Previous effects have no influence",
    )
    # Change which wrist is selected at the current time, preserving the
    # previous command, the observation and the history. The present contact
    # may change, but the gap must still reference the same predicted wrist.
    probe = dict(b, has_past=torch.ones_like(b["has_past"]))

    def select_wrist(left):
        now = b["q"].clone()
        now[:, 6], now[:, 13] = (0, 1) if left else (1, 0)
        return model.semantic_context(
            dict(probe, q=now), model.norm(now, "state").to(DTYPE)
        )

    left, right = select_wrist(True), select_wrist(False)
    require(not torch.equal(left["h"], right["h"]), "Wrist check lacks contrast")
    require(torch.equal(left["gap"], right["gap"]), "Wrist switch leaked into feedback")

    def corrupt(target):
        torch.manual_seed(113)
        return noisy_actions(target, b["length"], core.train_action_scheduler, 3, 0.65)

    target = model.norm(b["u"], "action")
    masked = torch.arange(32, device=q.device)[None] >= b["length"][:, None]
    noisy, _, _, w = corrupt(target)
    require(masked.any() and not w[masked].count_nonzero(), "Invalid action loss mask")
    require(
        torch.equal(corrupt(target + masked[:, :, None] * 55)[0], noisy),
        "Frame padding leaks labels",
    )
    return {
        "params": count(model),
        "uniform_max": maximum,
        "action_joint_max": float((u - ref1).abs().max()),
        "video_joint_max": float((vf - ref0).abs().max()),
        "future_influence": float((u - new_u).abs().max()),
        "wrist_influence_on_gap": float((left["gap"] - right["gap"]).abs().max()),
        "clock_change": float((change.float() - aa.float()).abs().mean()),
        "history_change": float(
            (observed["goal"] - other["goal"]).float().abs().mean()
        ),
    }


def check_batch(data, micro, device):
    """Always include real future frames, a full retry and padded keep targets."""
    table = data.table
    ids = data.train[table["remaining"][data.train] > 48][: micro - 2]
    b = cat(
        data.demos(ids, torch.zeros_like(ids), device),
        data.resets_batch("train", "retry", torch.tensor([3 * data.rank]), device),
        data.resets_batch("train", "keep", torch.tensor([data.rank]), device),
    )
    aux = {
        name: data.pairs("train", name, torch.arange(n) + n * data.rank, device)
        for name, n in (("pair", 8), ("choice", 2))
    }
    return b, aux


def paths(model, b):
    """Isolate action-only and effect-only gradients; total-loss gradients cannot prove either."""
    model.configure("joint")
    core = model.core
    q = model.norm(b["q"], "state").to(DTYPE)
    p = model.semantic_context(b, q)
    z = b["video"].detach().requires_grad_(True)
    hint = torch.randn(
        len(q), 2, core.video_expert.hidden_dim, device=q.device, requires_grad=True
    )
    sigma = q.new_tensor([[0.25, 0.5, 0.75, 1.0]], dtype=torch.float32).expand(
        len(q), 4
    )
    x = torch.randn_like(b["u"]).to(DTYPE)
    _, v = joint(
        core,
        z,
        q.new_full((len(q),), 500),
        x,
        sigma,
        q,
        b["text"],
        p["residual"],
        hint,
        model.config["recompute"],
    )
    prediction = model.absolute(x.float() - stair.expand(sigma) * v.float())
    with torch.autocast("cuda", dtype=DTYPE, enabled=q.is_cuda, cache_enabled=False):
        _, _, effect = model.semantic.supervised(p, b, prediction)
    action_head = core.action_expert.head.weight
    effect_grad = torch.autograd.grad(effect, action_head, retain_graph=True)[0]
    action_loss = (
        (v[:, :8].float() - x[:, :8].float() + model.norm(b["u"][:, :8], "action"))
        .square()
        .mean()
    )
    dz, dy, dvideo, dq, dsem = torch.autograd.grad(
        action_loss,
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
        "Future-only supervision has a gradient path to controls",
    )
    outputs = {
        "action_to_video": dvideo,
        "action_to_proprio": dq,
        "action_to_semantic": dsem,
        "effect_to_action": effect_grad,
        "action_to_current": dz[:, :, 0],
    }
    norms = {k: float(val.float().norm()) for k, val in outputs.items()}
    require(
        all(0 < v < float("inf") for v in norms.values()),
        f"Broken gradient paths {norms}",
    )
    return norms


def decision_paths(model, data):
    """Two trials where the sole successful action switches with visual evidence."""
    model.configure("joint")
    y = data.resets["train/choice"]["outcomes"]
    resolved = (y == torch.tensor([[True, False], [False, True]])).all((1, 2))
    ids = resolved.nonzero().flatten()
    device = model.core.device
    ids = ids[(2 * data.rank + torch.arange(2)) % len(ids)]
    b = data.pairs("train", "choice", ids, device)
    with torch.no_grad():
        both = dict(b, z=b["intact"])
        cache, r, eps = context(model, both)
        for x in (r, eps):
            require(torch.equal(x[::2], x[1::2]), "Different nonvisual pair inputs")
        del cache
        actions = torch.stack([b["nominal"], b["correction"]], 1).flatten(0, 1)
        a, y = preference(model, b, model.norm(actions, "action"))
        torch.testing.assert_close(a, y)
    loss = decision_loss(model, b)
    g = torch.autograd.grad(
        loss,
        (
            model.core.action_expert.head.weight,
            model.semantic.goals.inject[-1].weight,
        ),
    )
    row = {
        "decision_to_action": float(g[0].float().norm()),
        "decision_to_semantic": float(g[1].float().norm()),
    }
    require(
        all(0 < v < float("inf") for v in row.values()),
        "Broken action preference gradient",
    )
    return row


def gradients(model, b, aux):
    model.configure("joint")
    loss, values = model(b)
    pair, _, _, _ = model.paired(aux)
    (loss + pair).backward()
    result = {}
    for name, part in model.parts().items():
        params = list(part.parameters())
        require(all(p.grad is not None for p in params), f"Missing gradients in {name}")
        norm = torch.stack([p.grad.float().norm() for p in params]).norm()
        require(
            torch.isfinite(norm) and norm > 0, f"Nonfinite or empty {name} gradient"
        )
        result[name] = float(norm)
    require(
        not any(
            p.grad is not None or p.requires_grad for p in model.core.vae.parameters()
        ),
        "Unexpected VAE gradient",
    )
    require(values[-1] > 0 and values[-2] > 0 and values[2] > 0, "Missing supervision")
    model.zero_grad(set_to_none=True)
    return {"norms": result, "metrics": values.tolist(), "paired": float(pair.detach())}


def cpu():
    start = time.monotonic()
    torch.set_num_threads(24)
    config = read(CONF)
    torch.manual_seed(config["seed"])
    model = Model(torch.device("cpu"), config)
    data = Data(0, 1, config["seed"], test_parts=2)
    b, aux = check_batch(data, config["micro"], "cpu")
    print("Testing release equivalence and causal isolation", count(model))
    result = compatibility(model, b)
    print("Compatibility", result)
    result["paths"] = paths(model, b)
    result["paths"].update(decision_paths(model, data))
    result.update(gradients(model, b, aux))
    result.update(
        seconds=time.monotonic() - start,
        scope="CPU, first 100 demonstrations + training resets",
    )
    print(result)
    write(RUN / "checks/cpu.json", result)


if __name__ == "__main__":
    cpu()
