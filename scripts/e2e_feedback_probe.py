"""Post-training probe on archived forks with a shared, teacher-forced prefix.

Run from SGR-WAM after sourcing scripts/e2e_env.sh. No simulation or fitting.
Only the observed prefix and current image enter the policy. A cached plan is
compared with fresh denoising of the *same* four original noise blocks.
"""

from pathlib import Path

import torch
from nomoswam.semantic.rt_wam import DTYPE, prefill
from safetensors.torch import load_file

from sgr.e2e import RECOVERY, RUN, digest, read, write
from sgr.e2e.checkpoint import load_export
from sgr.e2e.data import select
from sgr.e2e.decision import alternatives, diagnostics, preference, summary
from sgr.e2e.network import Model
from sgr.e2e.policy import noise, uniform
from sgr.e2e.prepare import BASE, WORDS, groups
from sgr.feedback.rolling import denoise
from sgr.feedback.stair import shift
from sgr.large.vision import unpack


def inputs():
    physical = RECOVERY.with_name("physical.safetensors")
    meta = read(RECOVERY.with_suffix(".json"))
    if (
        digest(physical) != meta["inputs"][physical.name]
        or digest(RECOVERY) != meta["sha256"]
    ):
        raise ValueError("Changed archive")
    data = load_file(physical)
    mixed = load_file(RECOVERY)
    c = groups(data, "val", "choice")
    m = groups(mixed, "val", "choice")
    tr = groups(data, "val", "tracks")
    for key in ("q", "start", "task", "nominal", "correction", "outcomes"):
        torch.testing.assert_close(c[key], m[key], rtol=0, atol=0)
    for key in ("intact", "z"):
        if not torch.equal(data["latents"][c[key]], mixed["latents"][m[key]]):
            raise ValueError("Changed fork imagery")
    ids = []
    for k in range(len(c["q"])):
        match = (tr["start"] == c["start"][k]) & (tr["task"] == c["task"][k])
        match &= (tr["q"] == c["q"][k]).all(-1)
        match &= (tr["u"][:, :8] == c["nominal"][k]).all((1, 2))
        ids.append(match.nonzero().flatten().item())
    ix = torch.tensor(ids)
    if len(set(ids)) != len(ids) or tr["offset"][ix].min() < 3:
        raise ValueError("Insufficient unique histories")
    for j, i in enumerate(ids):
        first = i - int(tr["offset"][i])
        part = slice(first, i + 1)
        if not (
            (tr["task"][part] == c["task"][j]) & (tr["start"][part] == c["start"][j])
        ).all():
            raise ValueError("Prefix crossed episode")
        if not torch.equal(tr["offset"][part], torch.arange(i - first + 1)):
            raise ValueError("Missing prefix observation")
        if not torch.equal(tr["q"][first + 1 : i + 1], tr["u"][first:i, 7]):
            raise ValueError("Unaligned prefix commands")
    if not torch.equal(data["latents"][tr["z"][ix]], data["latents"][c["intact"]]):
        raise ValueError("Different clean endpoint")
    table = read(BASE)
    text = load_file(WORDS)
    ids = table["texts"] + torch.tensor(table["resets"]["val/choice_indices"])
    torch.testing.assert_close(text["pooled"][ids], m["language"], atol=0, rtol=0)
    c["language"] = text["pooled"][ids]
    c["text"] = (
        text["tokens"]
        .index_select(0, text["ids"][ids].flatten().long())
        .reshape(len(ids), 128, -1)
    )
    c["index"] = ix
    c["offset"] = tr["offset"][ix]
    return c, tr, unpack(data["latents"]), meta["tasks"]


def observe(model, b):
    state = model.norm(b["q"], "state").to(DTYPE)
    v = prefill(model.core, b["video"], state, b["text"])
    sem = model.semantic_context(b, state)
    return v, sem["residual"], state, sem["fail"].sigmoid()


def history(model, c, tr, z):
    # Teacher observations and commands, model's own evolving noisy action tail.
    off = c["offset"]
    starts = c["index"] - off
    tail = raw = None
    steps = model.config["substeps"]
    for j in range(int(off.max())):
        active = j < off
        i = starts + torch.minimum(off - 1, off.new_tensor(j))
        prev = i - int(j > 0)
        b = {
            "q": tr["q"][i],
            "text": c["text"],
            "language": c["language"],
            "video": z[tr["z"][i]][:, :, None],
            "past": z[tr["z"][prev]],
            "past_q": tr["q"][prev],
            "past_u": tr["u"][prev, :8] if j else tr["q"][i, None].expand(-1, 8, -1),
            "has_past": torch.full_like(active, j > 0),
        }
        v, r, _, _ = observe(model, b)
        eps = noise(off.device, j * 8, 8 if j else 32).expand(len(off), -1, -1)
        x = denoise(model.core, (v, r), shift(tail, eps), steps, j == 0)
        orig = shift(raw, eps)
        tail = x if j == 0 else torch.where(active[:, None, None], x, tail)
        raw = orig if j == 0 else torch.where(active[:, None, None], orig, raw)
    end = torch.cat([noise(off.device, int(t) * 8, 8) for t in off.tolist()])
    return shift(tail, end), shift(raw, end)


def separated(model, c, x):
    """Recompute the official preference without the jaws and without the arms."""
    left, right, pred, sign = alternatives(model, c, x)
    score, _ = preference(model, c, x)
    delta = right - left

    # Two arms, each with six joints and one gripper target.
    def reduce(t):
        t = t.unflatten(-1, (2, 7)).sum((-3, -2))
        return torch.stack((t[..., :6].sum(-1), t[..., 6]), -1)

    gap = reduce(delta.square())
    restricted = reduce((2 * pred - left - right) * delta) / gap.clamp_min(1e-5)
    return (
        torch.cat((score[..., None], restricted), -1),
        sign,
        (gap[..., 1] / gap.sum(-1)).flatten(),
    )


def paired(model, c, tr, z):
    cached, original = history(model, c, tr, z)

    def repeat(x):
        return x.repeat_interleave(2, 0)

    previous = c["index"] - 1
    current = z[torch.stack([c["intact"], c["z"]], 1).flatten()]
    b = {
        "q": repeat(c["q"]),
        "text": repeat(c["text"]),
        "language": repeat(c["language"]),
        "video": current[:, :, None],
        "past": repeat(z[tr["z"][previous]]),
        "past_q": repeat(tr["q"][previous]),
        "past_u": repeat(tr["u"][previous, :8]),
        "has_past": torch.ones(len(current), device=current.device, dtype=torch.bool),
    }
    v, sem, state, fail = observe(model, b)
    fresh = model.semantic_context(
        dict(b, has_past=torch.zeros_like(b["has_past"])), state
    )["residual"]
    steps = model.config["substeps"]
    scores = {}
    for carry, x in [(True, repeat(cached)), (False, repeat(original))]:
        name = "carry" if carry else "restart"
        for suffix, r in (("", sem), ("_no_history", fresh), ("_no_injection", None)):
            out = denoise(model.core, (v, r), x, steps, not carry)
            scores[name + suffix], y, share = separated(model, c, out)
    # Unified clock at this decision only. Use the same underlying noise.
    for name, r in (("common", sem), ("common_no_injection", None)):
        out = uniform(model.core, v, repeat(original), r)
        scores[name], y, share = separated(model, c, out)
    return (
        {k: v.cpu() for k, v in scores.items()},
        y.cpu(),
        share.cpu(),
        fail.view(-1, 2).cpu(),
    )


def metrics(s, y):
    if not torch.isfinite(s).all():
        raise ValueError("Non-finite command")
    result = summary(diagnostics(s, y))
    opposite = y[:, 0] * y[:, 1] < 0
    result["median_retry"] = s[y == 1].median().item()
    result["median_keep"] = s[y == -1].median().item()
    result["opposite_median_shift"] = (s[opposite, 1] - s[opposite, 0]).median().item()
    return result


@torch.inference_mode()
def probe(model, choice, tr, z, tasks):
    batches = []
    for ids in torch.arange(len(choice["q"])).split(8):
        c = {k: v.to(z.device) for k, v in select(choice, ids).items()}
        batches.append(paired(model, c, tr, z))
    labels = torch.cat([b[1] for b in batches])
    share = torch.cat([b[2] for b in batches])
    risk = torch.cat([b[3] for b in batches])
    scores = {k: torch.cat([b[0][k] for b in batches]) for k in batches[0][0]}
    retry_share = share[:, None].expand_as(labels)[labels == 1]
    if not torch.isfinite(share).all() or not torch.isfinite(risk).all():
        raise ValueError("Invalid contrast or risk")
    rows = [
        {
            "task": tasks[int(t)],
            "start": int(start),
            "step": int(off) * 8,
            "label": labels[i].tolist(),
            "jaw_share": share[i].item(),
            "risk": risk[i].tolist(),
            "score": {k: v[i].tolist() for k, v in scores.items()},
        }
        for i, (t, start, off) in enumerate(
            zip(choice["task"], choice["start"], choice["offset"], strict=True)
        )
    ]
    return {
        "states": rows,
        "score_order": ["full", "arms", "grippers"],
        "median_retry_jaw_share": retry_share.median().item(),
        "risk_classifier": summary(
            diagnostics(torch.where(risk >= 0.5, 1.0, -1.0), labels)
        ),
        **{
            section: {k: metrics(v[..., i], labels) for k, v in scores.items()}
            for i, section in enumerate(["metrics", "arms", "grippers"])
        },
    }


def main():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    cfg = read(RUN / "run.json")["identity"]["config"]
    done = read(RUN / "done.json")
    c, tr, z, tasks = inputs()
    print("Paired forks", len(c["q"]), flush=True)
    tr = {k: v.to(device) for k, v in tr.items()}
    z = z.to(device)
    model = Model(device, cfg).eval()
    scores = {"run": done["key"], "checkpoints": {}}
    for name in ("common", "rolling"):
        info = load_export(model, "best-" + name)
        if info["key"] != done["key"] or info["step"] != done["selected"][name]:
            raise ValueError("Unknown checkpoint")
        result = probe(model, c, tr, z, tasks)
        scores["checkpoints"][str(info["step"])] = dict(sha=info["sha"], **result)
        print(info["step"], flush=True)
        for key, vals in result["metrics"].items():
            print(
                key,
                *[
                    vals[k]
                    for k in (
                        "retry_hits",
                        "keep_hits",
                        "opposite_hits",
                        "median_retry",
                        "median_keep",
                        "mean_shift",
                    )
                ],
                flush=True,
            )
    write(Path("results/e2e_feedback.json"), scores)


if __name__ == "__main__":
    main()
