"""Atomically publish complete, hashed optimizer shards and standalone model exports."""

import hashlib
import os
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file

from ..feedback import RELEASE
from . import CACHE, RUN, digest, read, write
from .semantic import prior_files
from .sim import CONF


def identity():
    from nomoswam.semantic import rt_wam

    root = Path(__file__).parent
    sources = sorted(
        p
        for p in root.glob("*.py")
        if p.name not in {"report.py", "clock_probe.py", "status.py"}
    )
    for rel in (
        "binding/spatial",
        "binding/model",
        "feedback/stair",
        "feedback/alignment",
        "feedback/model",
        "feedback/rolling",
        "feedback/scenes",
        "feedback/evaluate",
        "feedback/rolling_data",
        "feedback/anchor",
        "feedback/intent",
        "feedback/centering",
        "feedback/completion",
        "feedback/native",
        "feedback/language",
        "feedback/support",
        "binding/spatial_decode",
        "large/vision",
        "robotwin/simulator",
        "robotwin/scene",
    ):
        sources.append(root.parent / (rel + ".py"))
    files = {str(p.relative_to(root.parent)): digest(p) for p in sources}
    vendor = Path(rt_wam.__file__).resolve().parents[3]
    wan = vendor / "third_party/FastWAM/src/fastwam/models/wan22"
    dependencies = [
        Path(rt_wam.__file__).resolve(),
        vendor / "src/nomoswam/data/samples.py",
    ]
    dependencies.extend(sorted(wan.rglob("*.py")))
    if not (wan / "mot.py").is_file():
        raise ValueError("Missing FastWAM sources")
    controls = [
        Path("runs/branch/intent.safetensors"),
        Path("runs/spatial/calibration.json"),
        Path("runs/centering/center.json"),
        Path("runs/centering/gate.json"),
    ]
    return {
        "config": read(CONF),
        "data": digest(CACHE / "ready.json"),
        "release": RELEASE,
        "priors": {k: digest(v) for k, v in prior_files().items()},
        "sources": files,
        "vendor": {str(p.relative_to(vendor)): digest(p) for p in dependencies},
        "controls": {str(p): digest(p) for p in controls},
        "panels": {k: digest(RUN / f"scenes/{k}.json") for k in ("monitor", "heldout")},
        "torch": str(torch.__version__),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "cublas": os.getenv("CUBLAS_WORKSPACE_CONFIG"),
    }


def sample_signature(model):
    """Low-cost cross-rank replica check, distinct from the SHA of a saved file."""
    samples = []
    for module in model.parts().values():
        for p in module.parameters():
            v = p.detach().view(-1)
            samples.append(v[:: max(1, v.numel() // 19)][:19].float())
    return hashlib.sha256(torch.cat(samples).cpu().numpy().tobytes()).hexdigest()


def gather(obj, world):
    if world == 1:
        return [obj]
    items = [None for _ in range(world)]
    dist.all_gather_object(items, obj)
    return items


def replica(model, world):
    ids = gather(sample_signature(model), world)
    if len(set(ids)) != 1:
        raise RuntimeError(f"Divergent replicas {ids}")
    return ids[0]


def optimizer_digests(opt):
    """Hash all local master weights, Adam states and counters during preflight."""
    groups = {}
    for name, buckets in opt.active.items():
        h = hashlib.sha256()
        for b in buckets:
            state = opt.opt.state[b.master]
            for v in (b.master, state["step"], state["exp_avg"], state["exp_avg_sq"]):
                h.update(v.detach().cpu().contiguous().numpy().reshape(-1).view("u1"))
        groups[name] = h.hexdigest()
    return gather(groups, opt.world)


def barrier(world):
    if world > 1:
        dist.barrier()


def file_row(p):
    return {"name": p.name, "bytes": p.stat().st_size, "sha": digest(p)}


def save(root, model, opt, signature, progress, *, keep=2):
    step = progress["step"]
    rank, world = opt.rank, opt.world
    folder = root / f"step-{step:07}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "complete.json").is_file():
        raise FileExistsError(f"Refusing to replace a completed checkpoint {folder}")
    check = replica(model, world)
    dst = folder / f"rank-{rank:02}.pt"
    tmp = dst.with_suffix(".partial")
    torch.save({"key": signature, "step": step, "optimizer": opt.state()}, tmp)
    tmp.replace(dst)
    files = gather(file_row(dst), world)
    if rank == 0:
        info = {
            "format": "sgr-shards-1",
            "key": signature,
            "world": world,
            "progress": progress,
            "files": files,
            "replica": check,
            "phase": model.phase,
        }
        write(folder / "complete.json", info)
        write(
            root / "latest.json",
            {"folder": folder.name, "sha": digest(folder / "complete.json")},
        )
        if keep:
            saved = sorted(root.glob("step-???????/complete.json"))
            for entry in saved[:-keep]:
                old = read(entry)
                if old["key"] == signature and old["progress"]["step"] < step:
                    remove(entry.parent, old)
    barrier(world)
    return folder


def remove(folder, info):
    # Remove only files owned by this writer.
    for row in info["files"]:
        p = folder / row["name"]
        if p.parent == folder and p.name.startswith("rank-") and p.suffix == ".pt":
            p.unlink(missing_ok=True)
    (folder / "complete.json").unlink(missing_ok=True)
    if not any(folder.iterdir()):
        folder.rmdir()


def latest(root):
    p = root / "latest.json"
    if not p.exists():
        return None
    key = read(p)
    manifest = root / key["folder"] / "complete.json"
    if manifest.parent.parent != root or digest(manifest) != key["sha"]:
        raise ValueError("Damaged checkpoint manifest")
    return manifest.parent


def restore(folder, model, opt, signature):
    info = read(folder / "complete.json")
    if (info["format"], info["key"], info["world"]) != (
        "sgr-shards-1",
        signature,
        opt.world,
    ):
        raise ValueError("Different code, data, optimizer layout or run")
    p = folder / f"rank-{opt.rank:02}.pt"
    if info["files"][opt.rank] != file_row(p):
        raise ValueError(f"Damaged checkpoint {p}")
    state = torch.load(p, weights_only=True, map_location="cpu", mmap=True)
    if state["key"] != signature or state["step"] != info["progress"]["step"]:
        raise ValueError("Wrong step")
    model.configure(info["phase"])
    opt.activate()
    opt.restore(state["optimizer"])
    if replica(model, opt.world) != info["replica"]:
        raise ValueError("Incorrect reconstruction of model parameters")
    return info["progress"]


def export(model, signature, step, name, extra=None):
    root = RUN / "models" / name
    root.mkdir(parents=True, exist_ok=True)
    path = root / "model.safetensors"
    tmp = path.with_suffix(".partial")
    state = {
        k + "." + key: v.detach().cpu().contiguous()
        for k, m in model.parts().items()
        for key, v in m.state_dict().items()
    }
    save_file(state, tmp)
    row = {
        "format": "sgr-e2e-1",
        "key": signature,
        "step": step,
        "config": model.config,
        "release": RELEASE,
        "replica": sample_signature(model),
        "bytes": tmp.stat().st_size,
        "sha": digest(tmp),
        "evaluation": extra,
    }
    tmp.replace(path)
    write(root / "model.json", row)
    return row


def load_export(model, name):
    root = RUN / "models" / name
    row = read(root / "model.json")
    path = root / "model.safetensors"
    if (
        row["release"] != RELEASE
        or row["format"] != "sgr-e2e-1"
        or row["config"] != model.config
        or digest(path) != row["sha"]
    ):
        raise ValueError("Wrong release or changed export")
    state = load_file(path)
    for group, part in model.parts().items():
        names = [k for k in state if k.startswith(group + ".")]
        part.load_state_dict(
            {k[len(group) + 1 :]: state.pop(k) for k in names}, strict=True
        )
    if state or sample_signature(model) != row["replica"]:
        raise ValueError("Incomplete model export")
    return row
