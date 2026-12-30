"""Validate the release, pair each training reset with its instruction and cache all T5 tokens."""

import argparse
import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from ..feedback.data import fold
from ..feedback.language import pooled
from ..feedback.rolling_data import commands
from . import CACHE, CONTROL, INDEX, RECOVERY, TARGETS, digest, read, split, write

WORDS = CACHE / "text.safetensors"
BASE = CACHE / "base.json"


def check_index(meta):
    if len(meta["episodes"]) != 27500 or len(meta["tasks"]) != 50:
        raise ValueError("Expected the full demonstration set")
    if digest(CONTROL) != meta["control_sha256"]:
        raise ValueError("Changed controls")
    q = np.load(CONTROL, mmap_mode="r")
    with np.load(TARGETS) as z:
        uv, pose = z["uv"], z["pose"]
        if (
            z["digest"].item() != meta["control_sha256"]
            or uv.shape != (len(q), 2, 2)
            or pose.shape != (len(q), 2, 3)
            or not (np.isfinite(pose).all() and np.isfinite(uv).all())
        ):
            raise ValueError("Wrong camera targets")
    totals = {k: Counter() for k in ("train", "val")}
    tasks = {k: Counter() for k in totals}
    offset = 0
    for i, ep in enumerate(meta["episodes"]):
        n = ep["n"]
        if (
            ep["id"] != i
            or ep["start"] != offset
            or len(ep["text"]) != 2
            or not all(0 <= j < len(meta["sentences"]) for j in ep["text"])
        ):
            raise ValueError("Broken episode mapping")
        block = q[offset : offset + n]
        u, lengths = commands(block, ep["frames"])
        if (
            not np.isfinite(block).all()
            or (lengths <= 0).any()
            or not np.allclose(u[:-1, 7], block[1:, :14], rtol=0, atol=1e-5)
        ):
            raise ValueError(f"Invalid command boundary in episode {i}")
        key = split(ep)
        tasks[key][ep["task"]] += 1
        totals[key].update(
            episodes=1,
            frames=ep["frames"],
            windows=n,
            video32=max(n - 4, 0),
            spatial48=max(n - 6, 0),
        )
        offset += n
    if (
        offset != len(q)
        or len(q) != meta["n"]
        or any(len(t) != 50 for t in tasks.values())
    ):
        raise ValueError("Incomplete train or validation set")
    if sum(v["frames"] for v in totals.values()) != 6075103:
        raise ValueError("Wrong frame count")
    return totals


def groups(tensors, subset, name):
    prefix = f"{subset}/{name}/"
    return {k[len(prefix) :]: v for k, v in tensors.items() if k.startswith(prefix)}


def check_forks():
    info = read(RECOVERY.with_suffix(".json"))
    if digest(RECOVERY) != info["sha256"] or info["config"] != digest(
        Path("configs/generalization.json")
    ):
        raise ValueError("Changed reset archive")
    points = load_file(RECOVERY)
    ids = {}
    text = []
    examples = {}
    seen = {}
    pooled_text = {}
    for s in ["train", "val"]:
        seen[s] = set()
        for kind in ("retry", "pair", "choice", "keep"):
            bank = groups(points, s, kind)
            n = len(bank["start"])
            if (
                info["train_examples"][s + "/" + kind] != n
                or any(len(t) != n for t in bank.values())
                or any(
                    not torch.isfinite(t).all()
                    for t in bank.values()
                    if t.is_floating_point()
                )
            ):
                raise ValueError(f"Non-finite or unpaired {s} {kind}")
            if kind == "retry" and (
                n % 3
                or not torch.equal(bank["stage"], torch.arange(n) % 3)
                or not torch.equal(bank["target"][0::3], bank["z"][1::3])
                or not torch.equal(bank["target"][1::3], bank["z"][2::3])
                or not torch.equal(bank["u"][::3, 8:], bank["u"][1::3, :16])
                or not torch.equal(bank["u"][::3, 16:], bank["u"][2::3, :8])
                or not torch.allclose(bank["q"][1::3], bank["u"][::3, 7], atol=0.002)
                or not torch.allclose(bank["q"][2::3], bank["u"][::3, 15], atol=0.002)
            ):
                raise ValueError("Inconsistent recovery blocks")
            if kind == "pair" and (bank["z"][:, 0] == bank["z"][:, 1]).any():
                raise ValueError("Indistinguishable reset states")
            examples[s + "/" + kind] = n
            keys = []
            for i, (task_id, start) in enumerate(
                zip(bank["task"].tolist(), bank["start"].tolist(), strict=True)
            ):
                task = info["tasks"][task_id]
                if not 1200000 <= start < 1250000 or fold(start) != s:
                    raise ValueError("Invalid training reset split")
                key = (task, start)
                if key not in ids:
                    source = "generalization" if start >= 1240000 else "feedback"
                    scene = read(
                        Path(
                            "runs",
                            source,
                            "scenes/train",
                            task,
                            str(start),
                            "scene.json",
                        )
                    )
                    if (
                        scene["split"] != "train"
                        or scene["transfer"]
                        or scene["task"] != task
                        or scene["start"] != start
                        or not scene["expert_success"]
                    ):
                        raise ValueError("Invalid training reset provenance")
                    ids[key] = len(text)
                    text.append(scene["instruction"])
                    pooled_text[key] = bank["language"][i]
                if not torch.equal(pooled_text[key], bank["language"][i]):
                    raise ValueError("Conflicting prompt")
                keys.append(ids[key])
                seen[s].add((task, start))
            examples[s + "/" + kind + "_indices"] = keys
    if seen["train"] & seen["val"]:
        raise ValueError("Reset train/validation overlap")
    return examples, text, torch.stack(list(pooled_text.values()))


def build():
    from nomoswam.config import PROMPT
    from nomoswam.data.samples import context
    from nomoswam.semantic.rt_wam import SHA, verify_files

    from ..feedback.foundation import Text

    torch.set_num_threads(1)
    CACHE.mkdir(exist_ok=True, parents=True)
    meta = read(INDEX)
    totals = check_index(meta)
    print("Verified all demonstration boundaries", totals)
    reset, notes, labels = check_forks()
    print("Verified recovery records", len(notes))
    frozen = load_file("cache/generalization/language.safetensors")["language"]
    pooled_gold = torch.cat([frozen, labels])
    text = Text()
    n = len(meta["sentences"])
    all_text = meta["sentences"] + notes
    order = list(dict.fromkeys(all_text))
    lookup = {v: i for i, v in enumerate(order)}
    rows = torch.tensor([lookup[v] for v in all_text])

    def get(key):
        try:
            x = context("robotwin", PROMPT.format(task=key))
        except FileNotFoundError:
            # Only native training reset instructions are allowed a fallback.
            if lookup[key] < n:
                raise
            x = text(key)
        if x.shape != (128, 4096) or not torch.isfinite(x).all():
            raise ValueError("Invalid T5 features")
        last = int(x.ne(0).any(-1).nonzero()[-1, 0]) + 1
        return x[:last].to(torch.bfloat16).clone(), pooled(x).to(torch.bfloat16)

    # Thread-safe loading of all published features. Encode any extra instructions
    # serially before opening workers so the text encoder is never shared by threads.
    for key in order[n:]:
        text(key)
    vectors = [torch.zeros(1, 4096, dtype=torch.bfloat16)]
    embeddings = []
    ids = torch.zeros((len(order), 128), dtype=torch.int32)
    offset = 1
    with ThreadPoolExecutor(12) as pool:
        for i, (tokens, v) in enumerate(pool.map(get, order)):
            vectors.append(tokens)
            embeddings.append(v)
            ids[i, : len(tokens)] = torch.arange(offset, offset + len(tokens))
            offset += len(tokens)
            if i % 3000 == 0:
                print("Text", i, "/", len(order))
    actual = torch.stack(embeddings)[rows]
    if not torch.equal(actual, pooled_gold):
        raise ValueError(
            f"T5 release mismatch: {(actual.float() - pooled_gold.float()).abs().max()}"
        )
    tensor = {
        "tokens": torch.cat(vectors),
        "ids": ids[rows].contiguous(),
        "pooled": actual,
    }
    tmp = WORDS.with_suffix(".partial")
    save_file(tensor, tmp)
    tmp.replace(WORDS)
    print("Packed", offset, "tokens")
    verify_files()
    sources = [INDEX, CONTROL, TARGETS, RECOVERY, WORDS, RECOVERY.with_suffix(".json")]
    result = {
        "format": "e2e-base-v1",
        "sources": {str(f): digest(f) for f in sources},
        "release": {str(f.name): sha for f, sha in SHA.items()},
        "examples": totals,
        "resets": reset,
        "texts": n,
        "extra_texts": len(notes),
        "unique_texts": len(order),
        "tokens": offset,
    }
    write(BASE, result)
    print("Validated", BASE, digest(BASE))


def audit_interventions():
    """Match the recovery trajectories and all four crossed results to raw simulation."""
    from ..feedback.contact import CLOSED
    from ..feedback.data import clean_block, outcomes, verified
    from ..feedback.harvest import propose

    info = read(RECOVERY.with_suffix(".json"))
    source = load_file(RECOVERY)
    audits = {}
    for subset in ("train", "val"):
        retries = groups(source, subset, "retry")
        choices = groups(source, subset, "choice")

        def index(g, i):
            return info["tasks"][int(g["task"][i])], int(g["start"][i])

        by_scene = {}
        for g, stride, kind in ((retries, 3, "retry"), (choices, 1, "choice")):
            for i in range(0, len(g["q"]), stride):
                by_scene.setdefault(index(g, i), []).append((kind, i))

        def audit(item, retries=retries, choices=choices):
            (task, start), indices = item
            legacy = start < 1240000
            origin = "feedback" if legacy else "generalization"
            branches = (
                ("expert", "release") if legacy else ("expert", "offset", "shallow")
            )
            found = Counter()
            for branch in branches:
                path = Path("runs", origin, "harvest", branch, task, str(start))
                if not (path / "control.json").is_file():
                    continue
                row = read(path / "control.json")
                if not row.get("attempts") or row.get("rejection"):
                    continue
                if (row["task"], row["start"]) != (task, start) or digest(
                    path / "data.npz"
                ) != row["archive"]:
                    raise ValueError(f"Changed simulation source {path}")
                with np.load(path / "data.npz") as f:
                    for trial in row["attempts"]:
                        t = trial["step"]
                        if verified(trial):
                            q = f[f"q_{t}"]
                            u = f[f"u_{t}"]
                            if not np.array_equal(
                                u, propose(q[0], f["reference"], q[0, 6::7] < CLOSED)
                            ):
                                raise ValueError(f"Unverified correction {path} {t}")
                            key = ("retry", q.tobytes(), u.tobytes())
                            found[key] += 1
                        if "intact" in trial and t + 8 <= len(f["commands"]):
                            q = f["miss_q"][f["miss_time"].tolist().index(t)]
                            if not np.array_equal(q, f["clean_q"][t // 8]):
                                raise ValueError(
                                    f"Crossed labels use different joints {path}"
                                )
                            alt = propose(q, f["reference"], q[6::7] < CLOSED)
                            items = (
                                q,
                                clean_block(f["commands"], t),
                                alt[:8],
                                outcomes(trial),
                            )
                            found[("choice", *(a.tobytes() for a in items))] += 1
            counts = Counter()
            for name, i in indices:
                if name == "retry":
                    items = (retries["q"][i : i + 3], retries["u"][i])
                else:
                    items = tuple(
                        choices[k][i]
                        for k in ("q", "nominal", "correction", "outcomes")
                    )
                key = (name, *(v.numpy().tobytes() for v in items))
                if found[key] <= 0:
                    raise ValueError(f"No measured {name} at {task} {start} row {i}")
                found[key] -= 1
                counts[("pulse" if legacy else "physical") + "_" + name] += 1
            return counts

        with ThreadPoolExecutor(6) as pool:
            counts = sum(pool.map(audit, by_scene.items()), Counter())
        y = choices["outcomes"].int()
        signed = y[:, :, 1] - y[:, :, 0]
        counts.update(
            keep=int((signed < 0).sum()),
            retry=int((signed > 0).sum()),
            opposite=int((signed.prod(1) < 0).sum()),
            scenes=len(by_scene),
        )
        audits[subset] = dict(counts)
    return audits


def keep_lengths():
    """Recover lengths before the historical archive repeated the last command."""
    from ..feedback.data import clean_block

    info = read(RECOVERY.with_suffix(".json"))
    bank = load_file(RECOVERY)
    lengths = {}
    for subset in ("train", "val"):
        group = groups(bank, subset, "keep")
        rows = {}
        for i, (tid, start) in enumerate(
            zip(group["task"].tolist(), group["start"].tolist(), strict=True)
        ):
            rows.setdefault((info["tasks"][tid], start), []).append(i)
        n = [None] * len(group["u"])
        for (task, start), indices in rows.items():
            source = "generalization" if start >= 1240000 else "feedback"
            witnessed = {}
            for branch in ("expert", "release"):
                path = Path("runs", source, "harvest", branch, task, str(start))
                if not (path / "data.npz").is_file():
                    continue
                meta = read(path / "control.json")
                if not meta["native"]:
                    continue
                with np.load(path / "data.npz") as data:
                    commands, q = data["commands"], data["clean_q"]
                if meta["normal_steps"] != len(commands):
                    raise ValueError("Unverified ordinary control sequence")
                for j, state in enumerate(q):
                    block = clean_block(commands, 8 * j)
                    key = (state.tobytes(), block.tobytes())
                    witnessed[key] = min(witnessed.get(key, 8), len(commands) - 8 * j)
            for i in indices:
                key = (group["q"][i].numpy().tobytes(), group["u"][i].numpy().tobytes())
                if key not in witnessed:
                    raise ValueError(f"Could not locate {task} {start} control {i}")
                n[i] = witnessed[key]
        if min(n) < 1:
            raise ValueError("Empty ordinary control")
        lengths[subset] = n
    return lengths


def overlap(meta):
    """Detect duplicate trajectories, without conflating shared captions with leakage."""
    signals = {
        k: {"train": set(), "val": set()} for k in ("visual", "commands", "text")
    }
    q = np.load(CONTROL, mmap_mode="r")
    for ep in meta["episodes"]:
        subset = split(ep)
        v = q[ep["start"] : ep["start"] + ep["n"], :350]
        signals["commands"][subset].add(hashlib.sha256(v.tobytes()).digest())
        signals["visual"][subset].add(ep["sha256"])
        signals["text"][subset].update(ep["text"])
    shared = {k: len(pair["train"] & pair["val"]) for k, pair in signals.items()}
    if shared["commands"] or shared["visual"]:
        raise ValueError(f"Duplicate train/validation trajectory {shared}")
    return shared


def finish():
    from nomoswam.semantic.rt_wam import verify_files

    from .video import chunks, verify

    base = read(BASE)
    verify_files()
    for path, sha in base["sources"].items():
        if digest(path) != sha:
            raise ValueError(f"Changed training file {path}")
    meta = read(INDEX)
    index = base["sources"][str(INDEX)]
    parts = list(chunks(meta))
    with ThreadPoolExecutor(6) as pool:
        rows = list(pool.map(lambda x: verify(*x, index), parts))
    if sum(r["count"] for r in rows) != meta["n"]:
        raise ValueError("Lost video clips")
    write(
        CACHE / "ready.json",
        {
            "format": "e2e-ready-v1",
            "base": digest(BASE),
            "overlap": overlap(meta),
            "interventions": audit_interventions(),
            "keep": keep_lengths(),
            "videos": [r["sha"] for r in rows],
            "n": meta["n"],
            "max_mae": max(r["max_mae"] for r in rows),
            "bytes": sum(r["bytes"] for r in rows),
        },
    )
    print("Fully checked", len(rows), "video shards", digest(CACHE / "ready.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    finish() if args.seal else build()
