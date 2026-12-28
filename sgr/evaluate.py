"""Held-out demo errors and causal image swaps on paired validation resets."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .data import demo_rows, load_index, resets
from .flow import RollingBuffer
from .policy import Bundle


@torch.inference_mode()
def evaluate(bundle, root, directory):
    net = bundle.net
    meta, tokens = load_index(root)
    device = bundle.device
    goals = net.instruction(tokens.to(device)).goals
    r = net.cfg.period
    groups = defaultdict(list)
    for e in meta["episodes"]:
        if e["split"] != "test":
            continue
        rgb, q, a, info = demo_rows(root, e)
        text = e["text"]
        for j in range(0, len(q), 128):
            image, s, cmd, labels = [
                torch.tensor(x[j : j + 128].copy(), device=device)
                for x in (rgb, q, a, info)
            ]
            patches = net.visual_tokens(image)
            active = labels[:, 1].long()
            g = goals[text, active]
            z = net.bottleneck(patches, g)
            p = net.progress(z, g).sigmoid()
            ctx = net.context(z, g, s, p)
            generator = torch.Generator(device=device).manual_seed(17 + j)
            u = RollingBuffer(net, generator, bundle.info["noise_scale"]).update(ctx, s)
            target = net.normalize(s, cmd)[:, :r]
            old = goals[text, (active - 1).clamp_min(0)]
            positive = net.progress(net.bottleneck(patches, old), old).sigmoid()
            pred = net.decode(s, u)
            groups[e["task"]].append(
                torch.stack(
                    [
                        (u - target).abs().mean((1, 2)),
                        (pred - cmd[:, :r]).abs().mean((1, 2)),
                        p,
                        positive,
                        (active > 0).float(),
                    ],
                    1,
                ).cpu()
            )
    demo = {}
    for task, lst in groups.items():
        err, act, neg, pos, seen = torch.cat(lst).unbind(1)
        demo[task] = {
            "count": len(err),
            "normalized_mae": float(err.mean()),
            "command_mae": float(act.mean()),
            "gate_specificity": float((neg <= net.cfg.threshold).float().mean()),
            "gate_sensitivity": float(
                (pos[seen.bool()] > net.cfg.threshold).float().mean()
            ),
        }
    # Counterfactual test. Use *identical* starting joints, language and Gaussian
    # samples, changing only RGB. Never feed object height to the actor.
    pairs = defaultdict(dict)
    for item, rgb, q, a, info in resets(directory, meta, "val"):
        pairs[item["task"], item["source_demo"]][item["variant"]] = (item, rgb[0], q[0])
    counter = []
    for (task, source), conditions in pairs.items():
        ok, good, q = conditions["normal_continue"]
        fail, bad, q_empty = conditions["miss_continue"]
        if not ok["elevated"] or not fail["empty"]:
            continue
        patches = net.visual_tokens(
            torch.as_tensor(np.stack([good, bad]), device=device)
        )
        sentence = ok["instruction"]
        g = bundle.instruction(sentence).goals[0]
        z = net.bottleneck(patches, g[1].expand(2, -1))
        probs = net.progress(z, g[1].expand(2, -1)).sigmoid()
        approach = net.progress(
            net.bottleneck(patches, g[0].expand(2, -1)), g[0].expand(2, -1)
        ).sigmoid()
        s = torch.as_tensor(q[None], device=device).expand(2, -1)
        ctx = net.context(z, g[1 + (probs > net.cfg.threshold).long()], s, probs)
        commands = []
        for example in ctx:
            gen = torch.Generator(device=device).manual_seed(71)
            block = RollingBuffer(net, gen, bundle.info["noise_scale"]).update(
                example[None], s[:1]
            )
            commands.append(net.decode(s[:1], block)[0])
        counter.append(
            {
                "task": task,
                "source": source,
                "p_lift": probs.tolist(),
                "p_contact": approach.tolist(),
                "q_raw_mae": float(np.abs(q - q_empty).mean()),
                "command_mae": float((commands[0] - commands[1]).abs().mean()),
                "correct_pair": bool(
                    probs[0] > net.cfg.threshold and probs[1] <= net.cfg.threshold
                ),
                "reachable": bool(
                    approach[1] > net.cfg.threshold and probs[1] <= net.cfg.threshold
                ),
            }
        )
    return {
        "weights": bundle.info["weights_sha256"],
        "test_demo": demo,
        "val_visual_swap": counter,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/reactive"))
    p.add_argument("--base", type=Path, default=Path("cache/loop-dense"))
    p.add_argument("--resets", type=Path, default=Path("cache/resets"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = evaluate(Bundle(args.checkpoint), args.base, args.resets)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print("Held out windows", sum(x["count"] for x in result["test_demo"].values()))
    rows = result["val_visual_swap"]
    print(
        "Paired decisions",
        sum(x["correct_pair"] for x in rows),
        "of",
        len(rows),
        "reachable",
        sum(x["reachable"] for x in rows),
    )


if __name__ == "__main__":
    main()
