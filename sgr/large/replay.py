"""Encode the three RoboTwin policy views for the evaluation dashboard."""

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
