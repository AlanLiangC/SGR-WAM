"""Export recorded policy observations for the local RoboTwin result viewer."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import os
import subprocess
import numpy as np


def video(path, frames, fps):
    ffmpeg = os.environ.get(
        "SGR_FFMPEG",
        str(Path(__file__).resolve().parents[3] / "RoboDojo_AL/.runtime/bin/ffmpeg"),
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".partial.mp4")
    height, width = frames.shape[2:4]
    args = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{3 * width}x{2 * height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as p:
        for head, left, right in frames:
            image = np.concatenate(
                [
                    head.repeat(2, axis=0).repeat(2, axis=1),
                    np.concatenate([left, right]),
                ],
                axis=1,
            )
            p.stdin.write(image.tobytes())
        p.stdin.close()
        if p.wait():
            raise RuntimeError("Failed to encode " + str(path))
    tmp.replace(path)


def pilot(root):
    report = json.loads((root / "report.json").read_text())

    def render(job):
        source, dest = job
        if dest.is_file():
            return
        with np.load(source) as z:
            video(dest, z["rgb"], 12.5)

    jobs = []
    for fold in ("train", "test", "confirm"):
        for scene in report[fold]["scenes"]:
            task, seed = scene["task"], scene["seed"]
            for key in ("fit", "joint", "observed", "contact"):
                if key not in scene:
                    continue
                source = (
                    root
                    / ("confirm/test" if fold == "confirm" else "scenes/" + fold)
                    / task
                    / str(seed)
                    / key
                    / "fresh.npz"
                )
                jobs.append(
                    (source, root / "replays" / f"{fold}-{task}-{seed}-{key}.mp4")
                )
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(render, jobs))
    print(len(jobs), "verified recordings")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/rt"))
    pilot(p.parse_args().root)
