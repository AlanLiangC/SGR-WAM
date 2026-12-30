"""Fixed, paired online monitoring and independent post-training rollouts."""

import argparse
import gc
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pipe
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file

from ..feedback import RELEASE, manifest_hash
from ..feedback.foundation import Text
from ..feedback.scenes import location
from ..robotwin.scene import sha
from . import RUN, digest, read, write
from .policy import Policy
from .sim import CONF, case, distribute, jobs


def sim_process(rank, world, panel, log, *, tag=None, conn=None):
    env = os.environ.copy()
    for k in list(env):
        if k.startswith(("TORCHELASTIC_", "NCCL_")) or k in (
            "LOCAL_RANK",
            "RANK",
            "MASTER_ADDR",
            "MASTER_PORT",
            "WORLD_SIZE",
        ):
            del env[k]
    physical = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[rank]
    root = Path.cwd()
    env.update(
        PYTHONPATH=f"{root}:{root.parent / 'RoboDojo_AL'}",
        CUDA_VISIBLE_DEVICES=physical,
        PYOPENGL_PLATFORM="egl",
        SGR_ROOT=str(root),
        SGR_RUN=str(RUN.resolve()),
    )
    args = [
        env["ROBOTWIN_PYTHON"],
        "-u",
        "-m",
        "sgr.e2e.sim",
        "--panel",
        panel,
        "--rank",
        str(rank),
        "--world",
        str(world),
    ]
    fds = ()
    if tag is not None:
        args.extend(["--pipe", str(conn.fileno()), "--tag", tag])
        fds = (conn.fileno(),)
    return subprocess.Popen(
        args, env=env, stdout=log, stderr=subprocess.STDOUT, pass_fds=fds
    )


def build(panel):
    world = len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))

    def run(rank):
        f = RUN / f"log/{panel}-scene-{rank}.log"
        with f.open("a") as log:
            code = sim_process(rank, world, panel, log).wait()
        if code:
            raise RuntimeError(f"Simulator failed. See {f}")

    with ThreadPoolExecutor(world) as pool:
        list(pool.map(run, range(world)))
    torch.set_num_threads(16)
    text = Text()
    refs = {}
    captions = {}
    for job in jobs(read(CONF), panel):
        ref = read(location(RUN, job) / "scene.json")
        if (
            not ref["expert_success"]
            or not ref["instruction"]
            or ref["opening"] != "direct"
        ):
            raise ValueError("Missing native demonstration")
        key = case(job)
        refs[key] = ref
        captions[ref["instruction"]] = (
            text(ref["instruction"]).to(torch.bfloat16).clone().contiguous()
        )
    if any(
        w.shape != (128, 4096) or not torch.isfinite(w).all() or w.abs().sum() == 0
        for w in captions.values()
    ):
        raise ValueError("Invalid evaluation text")
    dst = RUN / f"scenes/{panel}.safetensors"
    tmp = dst.with_suffix(".partial")
    save_file(captions, tmp)
    tmp.replace(dst)
    write(
        dst.with_suffix(".json"),
        {"key": manifest_hash(refs), "text": digest(dst), "n": len(refs)},
    )
    print(
        "Prepared",
        panel,
        len(refs),
        "direct starts",
        len(captions),
        "instructions",
        flush=True,
    )


def references(config, panel):
    dst = RUN / f"scenes/{panel}.safetensors"
    seal = read(dst.with_suffix(".json"))
    refs = {case(j): read(location(RUN, j) / "scene.json") for j in jobs(config, panel)}
    if seal != {"key": manifest_hash(refs), "text": digest(dst), "n": len(refs)}:
        raise ValueError("Changed monitor or held-out panel")
    return refs, load_file(dst)


def check_row(tag, ref, row, path, signature):
    if (
        row["tag"] != tag
        or row["branch"] != "normal"
        or row["weights"] != signature
        or row["opening"] != "direct"
        or row.get("pulse")
        or row.get("delay")
        or type(row["success"]) is not bool
        or not 0 < row["steps"] <= ref["limit"]
        or (not row["success"] and row["steps"] != row["limit"])
    ):
        raise ValueError(f"Invalid rollout {path}")
    for k in (
        "seed",
        "task",
        "start",
        "split",
        "instruction",
        "limit",
        "language",
        "transfer",
        "expert_success",
    ):
        if ref[k] != row[k]:
            raise ValueError(f"Changed {k} in {path}")
    if any(ref["initial"][k] != row["initial"][k] for k in ("q", "poses", "camera")):
        raise ValueError("Different initial camera, placement or joint state")
    v = np.load(path.with_suffix(".npy"))
    clip = path.with_suffix(".mp4")
    if (
        v.shape != (row["steps"], 14)
        or not np.isfinite(v).all()
        or sha(v.tobytes()) != row["commands"]
        or [e["step"] for e in row["events"]] != list(range(0, len(v), 8))
        or clip.stat().st_size < 500
        or digest(clip) != row["recording"]
    ):
        raise ValueError(f"Corrupt evidence for {path}")


def summarize(tag, panel, mode, step, signature, refs):
    baseline = "release" if panel == "monitor" else "control"
    records = []
    for key, ref in refs.items():
        path = RUN / f"eval/{tag}/{key}.json"
        row = read(path)
        check_row(tag, ref, row, path, signature)
        if tag == baseline:
            base = row
        else:
            src = RUN / f"eval/{baseline}/{key}.json"
            base = read(src)
            check_row(baseline, ref, base, src, RELEASE)
            if any(
                base[k] != row[k]
                for k in ("seed", "initial", "rgb", "instruction", "limit")
            ):
                raise ValueError(f"Unpaired physical start {key}")
        rec = {
            k: row[k]
            for k in (
                "task",
                "start",
                "seed",
                "instruction",
                "success",
                "steps",
                "interventions",
                "corrected",
                "resets",
                "commands",
                "recording",
                "rgb",
                "transfer",
                "limit",
            )
        }
        rec.update(
            base_success=base["success"],
            base_steps=base["steps"],
            base_commands=base["commands"],
        )
        records.append(rec)
    win = sum(r["success"] and not r["base_success"] for r in records)
    lose = sum(r["base_success"] and not r["success"] for r in records)
    n = win + lose
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(win, lose) + 1)) / 2**n)
    report = {
        "format": "e2e-eval-v1",
        "tag": tag,
        "baseline": baseline,
        "mode": mode,
        "panel": panel,
        "verified": True,
        "step": step,
        "total": len(records),
        "success": sum(r["success"] for r in records),
        "base": sum(r["base_success"] for r in records),
        "wins": win,
        "losses": lose,
        "paired_sign_p": p,
        "weights": signature,
        "records": records,
    }
    write(RUN / "reports" / (tag + ".json"), report)
    return {k: v for k, v in report.items() if k != "records"}


def rollout_panel(model, tag, panel, mode, step, signature, rank, world):
    refs, captions = references(model.config, panel)
    if mode == "release" and (step != 0 or signature != RELEASE):
        raise ValueError("Use a fresh verified FastWAM to evaluate the baseline")
    report = RUN / "reports" / (tag + ".json")
    if report.exists():
        old = read(report)
        if (old["weights"], old["mode"], old["step"]) != (signature, mode, step):
            raise ValueError("A different evaluation has the same tag")
        # Each member participates in a barrier before anyone publishes a new report.
        return synchronize_result(tag, panel, mode, step, signature, refs, rank, world)
    if world > 1:
        dist.barrier()
    gc.collect()
    torch.cuda.empty_cache()
    policy = Policy(model, mode, signature, text=captions.__getitem__)
    receiver, sender = Pipe()
    file = RUN / f"log/eval-{tag}-{rank}.log"
    with file.open("a") as log:
        worker = sim_process(rank, world, panel, log, tag=tag, conn=sender)
        sender.close()
        done = []
        try:
            assigned = distribute(refs, world)[rank]
            receiver.send(assigned)
            while True:
                if not receiver.poll(600):
                    raise TimeoutError(f"Simulator stalled. See {file}")
                kind, item = receiver.recv()
                if kind == "policy":
                    receiver.send(policy(item))
                elif kind == "case":
                    done.append(item)
                elif kind == "done":
                    if item != len(done) or done != assigned:
                        raise ValueError("Unexpected simulator coverage")
                    break
                else:
                    raise ValueError("Invalid simulator request")
            if worker.wait(timeout=90):
                raise RuntimeError(f"Simulator failed. See {file}")
        except EOFError as e:
            raise RuntimeError(f"Simulator disconnected. See {file}") from e
        finally:
            receiver.close()
            if worker.poll() is None:
                worker.terminate()
                try:
                    worker.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()
    del policy
    torch.cuda.empty_cache()
    return synchronize_result(tag, panel, mode, step, signature, refs, rank, world)


def synchronize_result(tag, panel, mode, step, signature, refs, rank, world):
    if world > 1:
        dist.barrier()
    res = [None]
    if not rank:
        res[0] = summarize(tag, panel, mode, step, signature, refs)
        print("Closed loop", res[0], flush=True)
    if world > 1:
        dist.broadcast_object_list(res, src=0)
    return res[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("monitor", "heldout"))
    build(parser.parse_args().panel)
