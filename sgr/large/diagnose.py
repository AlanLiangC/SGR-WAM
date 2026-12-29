"""Read-only diagnostic on recorded contacts. Never replay these commands into the simulator."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from ..flow import RollingBuffer
from .model import Config, LargeWAM
from .text import signature
from .vision import compact, encode, load_encoder, unpack


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def paired_inputs(pilot, aux, texts):
    rows = aux["rows"]
    pairs = aux["pairs"].flatten()
    q = rows[pairs, :14]
    labels = rows[pairs, 351].long().reshape(-1, 2)
    assert torch.all(labels[:, 0] == 2) and torch.all(labels[:, 1] == 1)
    assert torch.all(rows[pairs, 354] == 1)
    ids = rows[pairs, 353].long().tolist()
    names = [f"train-{i}" for i in range(len(pairs) // 2)]
    frames, joints = [], []
    for folder in sorted((pilot / "scenes/test/grab_roller").glob("*/matched")):
        record = json.loads((folder / "probe.json").read_text())
        prompt = json.loads((folder.parent / "expert.json").read_text())["instruction"]
        assert record["eligible"]
        names.append(folder.parent.name)
        for mode in ("normal", "miss"):
            with np.load(folder / (mode + ".npz")) as z:
                assert (
                    hashlib.sha256(z["rgb"].tobytes()).hexdigest()
                    == record[mode]["rgb"]
                )
                frames.append(z["rgb"])
                joints.append(z["q"])
                ids.append(texts.index(" ".join(prompt.split())))
    assert len(frames) == 6
    latent = encode(load_encoder("cuda"), frames).cpu()
    q = torch.cat([q, torch.from_numpy(np.stack(joints))])
    assert torch.equal(q[::2], q[1::2]) and ids[::2] == ids[1::2]
    features = unpack(compact(torch.cat([aux["latents"][pairs], latent]).cuda()))
    return names, features, q.cuda(), torch.tensor(ids, device="cuda"), len(pairs) // 2


def confusion(net, features, goals, phase):
    prob = net.progress(net.bottleneck(features, goals), goals).sigmoid()
    pos = phase == 2
    pred = prob > net.cfg.threshold
    return dict(
        tp=int((pos & pred).sum()),
        fp=int((~pos & pred).sum()),
        tn=int((~pos & ~pred).sum()),
        fn=int((pos & ~pred).sum()),
        brier=float(
            0.5 * ((1 - prob[pos]).square().mean() + prob[~pos].square().mean())
        ),
    )


def release_texts(cache):
    """All instruction variants actually used by the release loader for this task."""
    index = json.loads((cache / "index.json").read_text())
    ids = sorted(
        {t for e in index["episodes"] if e["task"] == "grab_roller" for t in e["text"]}
    )
    vectors = {}
    for path in sorted(cache.glob("text-*.safetensors")):
        with safe_open(path, framework="pt") as f:
            lo = int(f.metadata()["start"])
            table = f.get_slice("tokens")
            hi = lo + table.get_shape()[0]
            assert signature(index["sentences"][lo:hi]) == f.metadata()["digest"]
            for i in ids:
                if lo <= i < hi:
                    vectors[i] = table[i - lo : i - lo + 1]
    return [index["sentences"][i] for i in ids], torch.cat(
        [vectors[i] for i in ids]
    ).cuda()


def vary_text(net, features, tokens, n):
    """Cross each fixed positive and negative view with every release phrasing."""
    goals = net.instruction(tokens).goals[:, 1]
    predictions = []
    for block in goals.split(16):
        g = block.repeat_interleave(len(features), dim=0)
        z = net.bottleneck(features.repeat(len(block), 1, 1, 1), g)
        predictions.append(net.progress(z, g).sigmoid().view(len(block), -1, 2))
    p = torch.cat(predictions)
    summary = {}
    for name, scores in (("train", p[:, :n]), ("dev", p[:, n:])):
        normal, miss = scores.unbind(-1)
        pos = normal > net.cfg.threshold
        neg = miss <= net.cfg.threshold
        summary[name] = dict(
            pairs=normal.numel(),
            normal_accepted=int(pos.sum()),
            miss_rejected=int(neg.sum()),
            both_correct=int((pos & neg).sum()),
            all_scenes_correct=int((pos & neg).all(1).sum()),
            per_case_correct=(pos & neg).sum(0).tolist(),
            normal_median=float(normal.median()),
            miss_median=float(miss.median()),
        )
    return summary


def probe(net, scale, inputs, all_goals):
    names, features, q, ids, n = inputs
    goals = all_goals[ids]
    query = goals[:, 1]
    obs = net.bottleneck(features, query)
    p = net.progress(obs, query).sigmoid()
    # Check whether the lift readout is stable when only a roller instruction changes.
    variants = torch.unique(ids)
    swaps = []
    for text in variants:
        g = all_goals[text, 1].expand(len(ids), -1)
        swaps.append(net.progress(net.bottleneck(features, g), g).sigmoid())
    matrix = torch.stack(swaps, dim=1)

    def jaws(start, override=False, prompts=goals):
        g = prompts[:, start]
        z = net.bottleneck(features, g)
        prob = net.progress(z, g).sigmoid()
        if override:
            # Counterfactual for missed images only. Keep k=1 and supply p=0.
            prob = torch.zeros_like(prob)
        chosen = prompts[
            torch.arange(len(ids), device=q.device),
            start + (prob > net.cfg.threshold).long(),
        ]
        ctx = net.context(z, chosen, q, prob)
        out = []
        for i in range(len(q)):
            flow = RollingBuffer(
                net, torch.Generator(device=q.device).manual_seed(0), scale
            )
            current = q[i : i + 1]
            cmd = net.decode(current, flow.update(ctx[i : i + 1], current))
            out.append(cmd[0, 0, 6::7].tolist())
        return out

    fresh = jaws(0)
    lift = jaws(1)
    hold = jaws(1, override=True)
    action_swaps = [
        jaws(0, prompts=all_goals[t].expand(len(ids), -1, -1)) for t in variants
    ]
    cases = []
    for i, name in enumerate(names):
        a, b = 2 * i, 2 * i + 1
        cases.append(
            dict(
                case=name,
                split="train" if i < n else "dev",
                prompt=int(ids[a]),
                normal_p=float(p[a]),
                miss_p=float(p[b]),
                separates=bool(p[a] > net.cfg.threshold >= p[b]),
                normal_swap=matrix[a].tolist(),
                miss_swap=matrix[b].tolist(),
                normal_first_jaw=fresh[a],
                miss_first_jaw=fresh[b],
                miss_lift_query_jaw=lift[b],
                miss_hold_jaw=hold[b],
                normal_jaw_swap=[s[a] for s in action_swaps],
                miss_jaw_swap=[s[b] for s in action_swaps],
            )
        )
    return dict(prompt_ids=variants.tolist(), cases=cases)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=Path("runs/rt50"))
    parser.add_argument("--pilot", type=Path, default=Path("runs/rt"))
    parser.add_argument("--cache", type=Path, default=Path("cache/rt50"))
    parser.add_argument("--epochs", nargs="+", type=int, default=[7, 20, 30, 57, 65])
    args = parser.parse_args()
    src = args.cache / "native.safetensors"
    with safe_open(src, framework="pt") as f:
        texts = json.loads(f.metadata()["prompts"])
    aux = load_file(src)
    inputs = paired_inputs(args.pilot, aux, texts)
    release, tokens = release_texts(args.cache)
    validation = {
        r["epoch"]: r
        for r in map(
            json.loads, (args.run / "validation.jsonl").read_text().splitlines()
        )
    }
    out = dict(
        prompts=texts,
        release_roller_prompts=release,
        diagnostic="Static paired first views, direct query 1. Action probes use a cold buffer with seed 0.",
        epochs={},
    )
    rows = aux["rows"]
    for epoch in args.epochs:
        ckpt = args.run / "checkpoints" / f"epoch-{epoch:04}"
        info = json.loads((ckpt / "policy.json").read_text())
        assert info["epoch"] == epoch and info["native"] == digest(src)
        assert digest(ckpt / "policy.safetensors") == info["weights_sha256"]
        with torch.device("meta"):
            net = LargeWAM(Config(**info["config"]), info["stats"])
        net.load_state_dict(load_file(ckpt / "policy.safetensors"), assign=True)
        net.eval().cuda()
        entry = dict(weights=info["weights_sha256"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            goals = net.instruction(aux["tokens"].cuda()).goals
            for name, k in [("train", 1), ("validation", 3)]:
                ids = torch.where(rows[:, 354] == k)[0]
                entry[name] = confusion(
                    net,
                    unpack(compact(aux["latents"][ids].cuda())),
                    goals[rows[ids, 353].long().cuda(), 1],
                    rows[ids, 351].cuda(),
                )
            entry.update(probe(net, info["noise_scale"], inputs, goals))
            entry["release_swaps"] = vary_text(net, inputs[1], tokens, inputs[-1])
        val = entry["validation"]
        assert abs(val["brier"] - validation[epoch]["brier"]) < 0.002
        out["epochs"][epoch] = entry
        print(epoch, entry["train"], val, flush=True)
        del net
    path = args.run / "diagnostic.json"
    path.with_suffix(".partial").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    path.with_suffix(".partial").replace(path)


if __name__ == "__main__":
    main()
