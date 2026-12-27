"""Simulator-side recording in the same format as the web camera preview."""

from contextlib import ExitStack, contextmanager

import cv2
import numpy as np

from .motor import images


@contextmanager
def video_writers(stems, enabled):
    from utils.save_file import VideoStreamWriter

    with ExitStack() as stack:
        writers = []
        if enabled:
            for stem in stems:
                writer = VideoStreamWriter(str(stem.with_suffix(".mp4")), 480, 960, 3, fps=25)
                stack.callback(writer.close, announce=False)
                writers.append(writer)
        yield writers


def frame(obs):
    head, left, right = images(obs)
    hands = np.vstack(
        [cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA) for im in (left, right)]
    )
    return np.hstack([head, hands])
