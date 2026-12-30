"""Compare synchronized and rolling timesteps on training prefixes, without optimizing."""

import argparse

import numpy as np
import torch
from nomoswam.semantic.rt_wam import DTYPE, Codec, backbone, prefill
from safetensors.torch import load_file

from ..feedback.rolling import denoise
from ..feedback.stair import shift
from ..large.prepare import SHAPE, latent_file, latent_root
from . import CONTROL, INDEX, RUN, read, write
from .policy import uniform
from .prepare import WORDS


def inputs(loc):
    meta = read(INDEX)
    rows = np.load(CONTROL, mmap_mode="r")
    text = load_file(WORDS)
    latents = latent_root()
    for task in meta["tasks"]:
        eligible = (
            ep
            for ep in meta["episodes"]
            if ep["task"] == task and ep["id"] % 20 != 19 and ep["frames"] >= 64
        )
        e = next(eligible)
        j = 0
        if loc != "start":
            e = next(eligible)
            if loc == "contact":
                grips = rows[e["start"] : e["start"] + e["n"], 6:14:7]
                j = min(
                    e["n"] - 4,
                    max(0, int(np.abs(np.diff(grips, axis=0)).max(1).argmax()) - 1),
                )
            else:
                e = next(eligible)
                j = min(e["n"] - 4, e["n"] * 2 // 3)
        raw = latent_file(latents, e["id"]).read_bytes()
        z = np.frombuffer(raw, np.uint16).reshape(-1, *SHAPE)[j : j + 3]
        q = rows[e["start"] + j : e["start"] + j + 3, :14]
        u = rows[e["start"] + j, 14:350].reshape(24, 14)
        word = text["tokens"].index_select(0, text["ids"][e["text"][0]].long())
        yield (
            torch.from_numpy(z.copy()).view(DTYPE),
            torch.from_numpy(q.copy()),
            torch.from_numpy(u.copy()),
            word,
        )


@torch.inference_mode()
def probe(device, loc):
    torch.set_num_threads(24 if device.type == "cpu" else 1)
    codec = Codec()
    core = backbone(device)
    summary = []
    items = list(inputs(loc))
    seed = torch.Generator().manual_seed(0)
    for start in range(0, len(items), 10):
        z, q, target, text = [
            torch.stack(t) for t in zip(*items[start : start + 10], strict=True)
        ]
        state = torch.from_numpy(codec.normalize(q.numpy())).to(device, DTYPE)
        truth = torch.from_numpy(codec.normalize(target.numpy(), "action")).to(device)
        b = len(q)
        samples = {j: None for j in [1, 2, 3, 5]}
        commands = {j: [] for j in samples}
        replans = []
        for i in range(3):
            cache = prefill(
                core, z[:, i, :, None].to(device), state[:, i], text.to(device)
            )
            noise = torch.randn((b, 32 if not i else 8, 14), generator=seed).to(device)
            if i == 0:
                release = uniform(core, cache, noise)[:, :24]
                replans.append(release[:, :8])
            else:
                rng = torch.Generator().manual_seed(1000 + start + i)
                fresh = torch.randn((b, 32, 14), generator=rng).to(device)
                replans.append(uniform(core, cache, fresh)[:, :8])
            for n, previous in samples.items():
                x = shift(previous, noise)
                samples[n] = denoise(core, (cache, None), x, n, not i)
                commands[n].append(samples[n][:, :8])
        sets = {
            "release": release,
            "replan": torch.cat(replans, 1),
            **{str(n): torch.cat(commands[n], 1) for n in samples},
        }
        values = {
            key: (v - truth).abs().view(b, 3, -1).mean(-1).cpu().tolist()
            for key, v in sets.items()
        }
        summary.append(values)
        print(
            start,
            " ".join(f"{k}={np.mean(v):.4f}" for k, v in values.items()),
            flush=True,
        )
    result = {
        k: np.mean(np.concatenate([r[k] for r in summary]), 0).tolist()
        for k in summary[0]
    }
    print("Normalized action MAE by block, teacher observations", result, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loc", choices=("start", "contact", "late"), default="start")
    loc = parser.parse_args().loc
    write(
        RUN / f"checks/clock-{loc}.json",
        probe(torch.device("cuda" if torch.cuda.is_available() else "cpu"), loc),
    )
