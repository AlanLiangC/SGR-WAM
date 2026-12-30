"""Compare training and deployment on identical inputs and on consecutive validation windows."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from nomoswam.semantic.rt_wam import DTYPE, prefill
from safetensors.torch import load_file

from sgr.e2e import CACHE, CONTROL, INDEX, RUN, digest, network, read, split, write
from sgr.e2e.checkpoint import identity, load_export
from sgr.e2e.network import Model, joint, noisy_actions, prepare_video
from sgr.e2e.policy import noise, uniform
from sgr.e2e.prepare import BASE, WORDS
from sgr.e2e.video import CHUNK, paths
from sgr.feedback import manifest_hash, stair
from sgr.feedback.language import pooled
from sgr.feedback.rolling import denoise
from sgr.feedback.rolling_data import commands

TICKS = 6
MIN_FRAMES = 32 + (TICKS - 1) * 8


def clips():
    """One complete, centered validation sequence per task, in manifest order."""
    meta = read(INDEX)
    table = np.load(CONTROL, mmap_mode="r")
    seal = read(CACHE / "ready.json")
    if seal["base"] != digest(BASE) or digest(CONTROL) != meta["control_sha256"]:
        raise ValueError("Changed training data")
    tokens = load_file(WORDS)
    for task in meta["tasks"]:
        ep = next(
            e
            for e in meta["episodes"]
            if split(e) == "val" and e["task"] == task and e["frames"] >= MIN_FRAMES
        )
        index = ep["id"] // CHUNK
        path, info = paths(index)
        label = read(info)
        if (
            label["sha"] != seal["videos"][index]
            or path.stat().st_size != label["bytes"]
        ):
            raise ValueError("Changed video shard")
        data = np.load(path, mmap_mode="r")
        start = ep["start"]
        offset = start - label["start"]
        t = (ep["frames"] - MIN_FRAMES) // 16
        steps = t + np.arange(TICKS)
        past = (steps - 1).clip(min=0)
        control = table[start : start + ep["n"]]
        u, length = commands(control, ep["frames"])
        if not (length[steps] == 32).all() or not np.array_equal(
            u[steps[:-1], 8:], u[steps[1:], :24]
        ):
            raise ValueError("Misaligned 32-action training windows")
        word = ep["text"][0]
        text = tokens["tokens"].index_select(0, tokens["ids"][word].long())
        if not torch.equal(pooled(text).to(DTYPE), tokens["pooled"][word].to(DTYPE)):
            raise ValueError("Stale text context")
        yield (
            {"task": task, "episode": ep["id"], "start": int(t * 8)},
            {
                "video": torch.from_numpy(data[offset + steps]).view(DTYPE),
                "past": torch.from_numpy(data[offset + past, :, 0]).view(DTYPE),
                "q": torch.from_numpy(control[steps, :14]),
                "u": torch.from_numpy(u[steps]),
                "length": torch.from_numpy(length[steps]),
                "remaining": torch.from_numpy(ep["frames"] - steps * 8),
                "past_q": torch.from_numpy(control[past, :14]),
                "past_u": torch.from_numpy(
                    np.where(
                        (steps > 0)[:, None, None],
                        u[past, :8],
                        control[steps, None, :14],
                    )
                ),
                "has_past": torch.from_numpy(steps > 0),
                "text": text.expand(TICKS, -1, -1),
                "language": tokens["pooled"][word].expand(TICKS, -1),
            },
        )


def batch(samples, i, device):
    return {
        k: torch.stack([s[k][i] for _, s in samples]).to(device) for k in samples[0][1]
    }


def alignment(model, b):
    """Force all cold schedules plus steady state. Keep dropout off for path equivalence."""
    core = model.core
    q = model.norm(b["q"], "state").to(DTYPE)
    target = model.norm(b["u"], "action")
    s = torch.tensor(
        [[1, 1, 1, 1], [0.75, 1, 1, 1], [0.50, 0.75, 1, 1], [0.25, 0.50, 0.75, 1]],
        device=q.device,
    ).repeat(2, 1)
    eps = torch.randn_like(target)
    tick = torch.arange(4, device=q.device).repeat(2)
    actual, active = stair.clock(tick, torch.zeros_like(tick), 1)
    torch.testing.assert_close(actual, s, atol=0, rtol=0)
    # Use the real loss input construction with fixed choices of stage and source.
    with (
        patch.object(stair, "sample_times", return_value=(actual, active)),
        patch.object(torch, "randn_like", return_value=eps),
    ):
        x, sigma, vstar, w = noisy_actions(
            target, b["length"], core.train_action_scheduler, 1, 1.0
        )
    scale = stair.expand(s)
    torch.testing.assert_close(
        x, torch.lerp(target, eps, scale).to(DTYPE), atol=0, rtol=0
    )
    torch.testing.assert_close(vstar, eps - target, atol=0, rtol=0)
    torch.testing.assert_close(w > 0, stair.expand(active).squeeze(-1))
    p = model.semantic_context(b, q)
    z, t, _, real = prepare_video(b, core.train_video_scheduler)
    hint = model.motion(target.reshape(len(x), 2, -1)) * real[:, :, None]

    def train_path(z, hint):
        return joint(core, z, t, x, sigma, q, b["text"], p["residual"], hint, 0)[1]

    reference = train_path(z, hint)
    z[:, :, 1:] = torch.randn_like(z[:, :, 1:])
    perturbed = train_path(z, torch.randn_like(hint))
    torch.testing.assert_close(reference, perturbed, atol=0, rtol=0)
    cache = prefill(core, b["video"][:, :, :1], q, b["text"])
    pred = stair.velocity(core, cache, x, sigma, p["residual"])
    delta = (pred.float() - reference.float()).abs()
    if not cache[-1][:, -32:].all():
        raise ValueError("Action self-attention is no longer bidirectional")
    # For a short training target the unsupervised suffix is pure noise.
    # Check how much that input can affect the supervised first block.
    fixed = s[3:4].expand(len(x), -1)
    whole = torch.lerp(target, eps, stair.expand(fixed)).to(DTYPE)
    full_v = stair.velocity(core, cache, whole, fixed, p["residual"])
    suffix_delta = {}
    for length in (8, 16, 24):
        truncated = whole.clone()
        truncated[:, length:] = eps[:, length:]
        short_v = stair.velocity(core, cache, truncated, fixed, p["residual"])
        diff = (short_v[:, :8].float() - full_v[:, :8].float()).abs() / 4
        suffix_delta[str(length)] = float(diff.mean())
    # This is the last use of this temporary model. Cast the actual exported
    # parameters in memory only, retaining the same rounded embedding inputs.
    del cache
    torch.cuda.empty_cache()
    core.mot.float()
    core.proprio_encoder.float()
    t32 = t.to(DTYPE).float()
    sig32 = (sigma * 1000).to(DTYPE).float() / 1000
    text32 = b["text"].float()
    with patch.object(network, "DTYPE", torch.float32):
        joint32 = joint(
            core,
            z.float(),
            t32,
            x.float(),
            sig32,
            q.float(),
            text32,
            p["residual"].float(),
            hint.float(),
            0,
        )[1]
        cache32 = prefill(core, b["video"][:, :, :1].float(), q.float(), text32)
        pred32 = stair.velocity(core, cache32, x.float(), sig32, p["residual"].float())
    delta32 = (pred32 - joint32).abs()
    if not torch.isfinite(delta32).all():
        raise ValueError("Non-finite FP32 check")
    v = p["residual"].float().abs().mean()
    if not v > 0 or not torch.isfinite(delta).all():
        raise ValueError("Missing semantic conditioning or non-finite velocity")
    weights = w[3, ::8]
    return {
        "cases": len(x),
        "times_bf16": (s[3] * 1000).to(DTYPE).float().tolist(),
        "joint_vs_prefill_max": float(delta.max()),
        "joint_vs_prefill_mean": float(delta.mean()),
        "fp32_joint_vs_prefill_max": float(delta32.max()),
        "fp32_joint_vs_prefill_mean": float(delta32.mean()),
        "truncated_first_block_delta": suffix_delta,
        "changed_future_max": float((reference - perturbed).abs().max()),
        "mean_abs_residual": float(v),
        "steady_weights": weights.tolist(),
        "steady_shares": (weights / weights.sum()).tolist(),
        "steady_training_probability": model.config["rolling_fraction"] * 13 / 16,
    }


def lengths():
    meta = read(INDEX)
    remaining = np.concatenate(
        [
            e["frames"] - 8 * np.arange(e["n"])
            for e in meta["episodes"]
            if split(e) == "train"
        ]
    )
    return {
        "demo_windows": len(remaining),
        "shorter_than_24": int((remaining < 24).sum()),
        "shorter_than_32": int((remaining < 32).sum()),
        "retry_windows": read(BASE)["resets"]["train/retry"],
    }


def sequences(model, samples):
    """All policies read the same demonstrator history. Only the noisy buffer is rolled."""
    core = model.core
    device = core.device
    carry = source = None
    out = []
    for i in range(TICKS):
        b = batch(samples, i, device)
        q = model.norm(b["q"], "state").to(DTYPE)
        target = model.norm(b["u"], "action")
        sem = model.semantic_context(b, q)
        cache = prefill(core, b["video"][:, :, :1], q, b["text"])
        ctx = cache, sem["residual"]
        fresh = noise(device, 8 * i, 8 if i else 32).expand(len(samples), -1, -1)
        source = stair.shift(source, fresh)
        before = stair.shift(carry, fresh)
        carry = denoise(core, ctx, before, 1, i == 0)
        reset = denoise(core, ctx, source, 1, True) if i else carry
        common = uniform(core, cache, source, sem["residual"])
        # Deliberately isolated teacher diagnostic, never used to select an action.
        scale = stair.expand(target.new_tensor([[0.25, 0.50, 0.75, 1.0]]))
        teacher = torch.lerp(target, source, scale)
        teacher_out = denoise(core, ctx, teacher, 1, False)

        def error(x, target=target):
            return (x[:, :8] - target[:, :8]).abs().mean((1, 2))

        out.append(
            torch.stack(
                [error(carry), error(reset), error(common), error(teacher_out)], 1
            )
        )
    return torch.stack(out, 1).cpu().numpy()


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(48219)
    done = read(RUN / "done.json")
    if done["key"] != manifest_hash(identity()):
        raise ValueError("Different experiment")
    md = read(RUN / "models/best-rolling/model.json")
    model = Model(torch.device("cuda", 0), md["config"]).eval()
    if (
        load_export(model, "best-rolling") != md
        or md["step"] != 3427
        or md["key"] != done["key"]
    ):
        raise ValueError("Wrong export")
    samples = list(clips())
    err = []
    for i in range(0, len(samples), 8):
        err.append(sequences(model, samples[i : i + 8]))
        print("Clips", i + len(err[-1]), flush=True)
    v = np.concatenate(err)
    if not np.isfinite(v).all() or len(samples) != 50:
        raise ValueError("Incomplete validation")
    check = alignment(model, batch(samples[:8], 3, model.core.device))
    print("Alignment", check, flush=True)
    keys = ["carry", "restart", "uniform", "teacher_only"]
    result = {
        "run": md["key"],
        "step": md["step"],
        "weights": md["sha"],
        "alignment": check,
        "training_lengths": lengths(),
        "tasks": len(samples),
        "ticks": TICKS,
        "per_tick_mae": dict(zip(keys, v.mean(0).T.tolist(), strict=True)),
        "fully_rolled_mae": dict(
            zip(keys, v[:, 3:].mean((0, 1)).tolist(), strict=True)
        ),
        "carry_better_than_restart": int(
            (v[:, 3:, 0].mean(1) < v[:, 3:, 1].mean(1)).sum()
        ),
    }
    print(result["fully_rolled_mae"], flush=True)
    result["records"] = [
        {**r, **dict(zip(keys, a.T.tolist(), strict=True))}
        for (r, _), a in zip(samples, v, strict=True)
    ]
    write(Path("results/e2e_clock_audit.json"), result)


if __name__ == "__main__":
    main()
