"""Prepare a shared monitor and a new paired test set, before either run starts."""

import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors.torch import save_file

from ..e2e import RUN, digest, read, write
from ..e2e.evaluate import references
from ..e2e.sim import case, jobs
from ..feedback import manifest_hash
from ..feedback.foundation import Text
from ..feedback.scenes import location
from . import CONF, SHARED
from .simulator import worker


def build(panel):
    cfg = read(CONF)
    folder = SHARED / "scenes"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = folder / (panel + ".json")
    archive = Path("runs/e2e/scenes")
    if stamp.exists():
        return references(cfg, panel)[0]
    if panel == "monitor" and (archive / "monitor.json").exists():
        if read("configs/e2e.json")["monitor"] != cfg["monitor"]:
            raise ValueError("Archived monitor uses a different configuration")
        shutil.copytree(archive / panel, folder / panel, dirs_exist_ok=True)
        shutil.copyfile(archive / "monitor.safetensors", folder / "monitor.safetensors")
        write(stamp, read(archive / "monitor.json"))
        return references(cfg, panel)[0]

    world = len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))

    def run(rank):
        path = SHARED / "log" / f"prepare-{panel}-{rank}.log"
        with path.open("a") as log:
            if worker(SHARED, rank, world, panel, log).wait():
                raise RuntimeError(f"Failed to prepare scenes, see {path}")

    with ThreadPoolExecutor(world) as pool:
        list(pool.map(run, range(world)))
    torch.set_num_threads(16)
    text = Text()
    refs, contexts = {}, {}
    for job in jobs(cfg, panel):
        ref = read(location(SHARED, job) / "scene.json")
        if not (
            ref["opening"] == "direct"
            and ref["expert_success"]
            and ref["instruction"]
            and all(ref[k] == v for k, v in job.items())
            and job["start"] <= ref["seed"] < job["start"] + 80
        ):
            raise ValueError(f"Bad test case: {case(job)}")
        refs[case(job)] = ref
        caption = ref["instruction"]
        if caption not in contexts:
            x = text(caption).to(torch.bfloat16).cpu().contiguous().clone()
            if (
                x.shape != (128, 4096)
                or not torch.isfinite(x).all()
                or not x.count_nonzero()
            ):
                raise ValueError("Invalid T5 context")
            contexts[caption] = x
    path = stamp.with_suffix(".safetensors")
    tmp = stamp.with_suffix(".partial")
    save_file(contexts, tmp)
    tmp.replace(path)
    write(stamp, {"key": manifest_hash(refs), "text": digest(path), "n": len(refs)})
    return references(cfg, panel)[0]


def main():
    if SHARED.resolve() != RUN.resolve():
        raise ValueError("Run with SGR_RUN=cache/streams")
    (SHARED / "log").mkdir(parents=True, exist_ok=True)
    monitor = build("monitor")
    print("Verified fixed monitor", len(monitor), flush=True)
    heldout = build("heldout")
    for key in ("seed", "rgb"):
        # A repeated seed number from a different task is not a repeated start.
        if {(r["task"], r[key]) for r in monitor.values()} & {
            (r["task"], r[key]) for r in heldout.values()
        }:
            raise ValueError(f"Monitor/heldout overlap: {key}")
    print("Verified paired test panel", len(heldout), flush=True)


if __name__ == "__main__":
    main()
