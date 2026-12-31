"""Read-only inputs common to both machines and an architecture-bound experiment key."""

import argparse
import os
import shutil
from pathlib import Path

import torch

from ..e2e import CACHE, RUN, checkpoint, digest, read
from ..e2e.evaluate import references
from ..e2e.prepare import BASE
from ..feedback import manifest_hash
from . import NAMES, SHARED, config, run_dir
from .history import STAMP, check_history
from .solver import check_solver


def require_root(name):
    if RUN.resolve() != run_dir(name).resolve() or RUN.is_symlink():
        raise ValueError(
            "Use the matching training script and its isolated run directory"
        )


def stage(name):
    require_root(name)
    c = config(name)
    check_solver(c)
    seal = read(CACHE / "ready.json")
    meta = read(BASE)
    if (
        seal["base"] != digest(BASE)
        or seal["overlap"]["commands"]
        or seal["overlap"]["visual"]
        or len(seal["videos"]) != 550
    ):
        raise ValueError("Invalid E2E training seal")
    history = check_history()
    for part, stats in history["folds"].items():
        if stats["n"] != seal["interventions"][part]["physical_choice"]:
            raise ValueError("Partial histories")
    source, dest = SHARED / "scenes", RUN / "scenes"
    # Publish each panel's seal last so an interrupted stage may be retried.
    dest.mkdir(parents=True, exist_ok=True)
    for panel in ("monitor", "heldout"):
        stamp = dest / (panel + ".json")
        src = source / stamp.name
        if not stamp.exists():
            shutil.copytree(source / panel, dest / panel, dirs_exist_ok=True)
            shutil.copyfile(
                src.with_suffix(".safetensors"), stamp.with_suffix(".safetensors")
            )
            tmp = stamp.with_suffix(".partial")
            shutil.copyfile(src, tmp)
            tmp.replace(stamp)
        if digest(src) != digest(stamp):
            raise ValueError(f"Experiment already uses different {panel} scenes")
        references(c, panel)
    # Reuse the release rollouts on the identical fixed monitor, with every
    # camera, command and video rechecked by the normal evaluator before use.
    base = Path("runs/e2e")
    if (base / "reports/release.json").is_file() and not (
        RUN / "reports/release.json"
    ).exists():
        if read(base / "scenes/monitor.json") == read(dest / "monitor.json"):
            shutil.copytree(
                base / "eval/release", RUN / "eval/release", dirs_exist_ok=True
            )
    print(name, meta["examples"], history["folds"], flush=True)


def identity(c):
    name = c["architecture"]
    require_root(name)
    check_solver(c)
    out = checkpoint.identity()
    out["config"] = c
    out.pop("controls")  # no scripted controllers or external gates
    root = Path(__file__).parent
    files = sorted(root.glob("*.py")) + [root.parent / "react.py"]
    if name == "oneflow":
        import oneflow_policy

        package = (
            SHARED.parent / "oneflow" / c["solver"]["revision"] / "src/oneflow_policy"
        )
        if package.resolve() != Path(oneflow_policy.__file__).resolve().parent:
            raise ValueError("OneFlow import is not the pinned checkout")
        files.append(root.parent / "oneflow.py")
        out["oneflow"] = {
            str(p.relative_to(package)): digest(p)
            for p in sorted(package.rglob("*.py"))
        }
    out["stream_sources"] = {str(p.relative_to(root.parent)): digest(p) for p in files}
    out["fork_history"] = digest(STAMP)
    out["gpu"] = {
        "name": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "cuda": torch.version.cuda,
        "order": os.environ.get("CUDA_DEVICE_ORDER"),
    }
    return out


def experiment(c):
    info = identity(c)
    return info, manifest_hash(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=NAMES)
    stage(parser.parse_args().name)
