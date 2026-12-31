"""RoboDojo_AL bridge. Run the same RoboTwin rollout as the OneFlow evaluation."""

import os
import subprocess
import time
from contextlib import contextmanager
from multiprocessing import Pipe
from pathlib import Path

import cv2
import numpy as np

from web.common import command, progress

from ..deploy import descriptor
from ..e2e import RUN, digest, read, write
from ..e2e.sim import build_native
from ..feedback.evaluate import resize, rollout
from ..feedback.scenes import location, reopen_native
from ..large.replay import video
from .simulator import init

ROOT = Path(os.environ["SGR_ROOT"])
MODEL = RUN / "models/best"


@contextmanager
def worker():
    local, child = Pipe()
    proc = subprocess.Popen(
        [
            "bash",
            "-c",
            'source scripts/e2e_env.sh && exec python -u -m sgr.deploy serve "$1"',
            "oneflow",
            str(child.fileno()),
        ],
        cwd=ROOT,
        pass_fds=(child.fileno(),),
    )
    child.close()

    def request(msg):
        local.send(msg)
        if not local.poll(600):
            raise TimeoutError("No response from OneFlow")
        return local.recv()

    try:
        yield request
    finally:
        if proc.poll() is None:
            try:
                local.send(None)
                proc.wait(20)
            except (OSError, subprocess.TimeoutExpired):
                proc.kill()
                proc.wait()
        local.close()


def scene_path(folder, task, seed):
    for p in sorted((RUN / "scenes").glob(f"*/{task}/*/scene.json")):
        scene = read(p)
        if scene["task"] == task and scene["seed"] == seed:
            return p.parent
    job = dict(
        task=task,
        start=seed,
        language="unseen",
        split="interactive",
        transfer=task in read(ROOT / "configs/generalization.json")["transfer_tasks"],
    )
    build_native(folder, job, None)
    return location(folder, job)


def preview(folder, episode, rgb, prior, event, limit):
    head, left, right = resize(rgb)
    frame = np.hstack([cv2.resize(head, (640, 480)), np.vstack([left, right])])
    tmp = folder / "preview.jpg"
    if not cv2.imwrite(str(tmp), frame[:, :, ::-1]):
        raise RuntimeError("Could not write preview")
    tmp.replace(folder / "live.jpg")
    prior.append(dict(event, episode=episode))
    write(folder / "decisions.json", prior)
    progress(
        folder,
        "仿真中",
        episode=episode,
        step=event["step"],
        limit=limit,
        unit="动作",
        frame=time.time_ns(),
    )


def episode_run(folder, info, task, seed, number, request, prior):
    progress(folder, "校验开局", episode=number)
    source = scene_path(folder, task, seed)
    env, scene = reopen_native(source)
    try:
        original = read(source / "scene.json")
        if scene["rgb"] != original["rgb"] or scene["opening"] != "direct":
            raise ValueError("Initial image does not match the selected seed")

        def live(msg):
            reply = request(msg)
            if isinstance(msg, str):
                if reply != info["weights_sha256"]:
                    raise ValueError("Unexpected model revision")
            else:
                preview(folder, number, msg[0], prior, reply[1], scene["limit"])
            return reply

        row, data, frames = rollout(env, scene, live, "normal")
        row.update(
            requested_seed=seed,
            epoch=info["epoch"],
            step=info["step"],
            score=float(row["success"]),
            opening="direct",
            mode="oneflow",
        )
        np.save(folder / f"{number}.npy", data["commands"])
        video(folder / f"{number}.mp4", np.stack(frames), 6.25)
        write(folder / f"{number}.json", row)
        progress(
            folder,
            "回合完成",
            episode=number,
            step=row["steps"],
            limit=row["limit"],
            unit="动作",
        )
        print(task, row["seed"], row["success"], row["steps"], flush=True)
        return row["seed"] + 1
    finally:
        env.close_env(clear_cache=True)


def main():
    folder, cfg = command()
    info = descriptor()
    if (
        cfg["benchmark"] != "RoboTwin"
        or cfg["suite"] != "demo_clean"
        or cfg["policy"] != "sgr_oneflow"
    ):
        raise ValueError("Expected RoboTwin demo_clean and SGR-WAM")
    if cfg["task"] not in info["tasks"] or read(MODEL / "policy.json") != info:
        raise ValueError("Missing task or changed model")
    write(
        folder / "weights.json",
        dict(
            name="SGR-WAM · OneFlow",
            step=info["step"],
            epoch=info["epoch"],
            taskSplit="seen",
            revision=info["weights_sha256"],
            policyRevision=digest(MODEL / "policy.json"),
            source="project",
            path=str(MODEL),
            bytes=info["bytes"],
            baseRevision=info["release"],
            downloadBytes=0,
            files=2,
            parameters=info["parameters"],
            period=info["period"],
            horizon=info["horizon"],
        ),
    )
    progress(folder, "加载 SGR-WAM · OneFlow")
    init()
    prior = []
    seed = cfg["seed"]
    with worker() as request:
        for number in range(1, cfg["episodes"] + 1):
            seed = episode_run(folder, info, cfg["task"], seed, number, request, prior)


if __name__ == "__main__":
    main()
