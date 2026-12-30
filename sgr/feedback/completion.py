"""Detect motion stalls and transfer the remaining motion from demonstrated contacts."""

from pathlib import Path

import numpy as np

from .scenes import read
from .support import coordinates

PERIOD = 24
WINDOW = 72
SPREAD = 0.25
NEIGHBORS = 16
QUANTILE = 0.85
FACTOR = 1.3
MINIMUM = 0.025


def deadline(lengths):
    return PERIOD * int(np.ceil(np.quantile(lengths, QUANTILE) * FACTOR / PERIOD))


def stalled(history, after):
    """Earliest 24-command boundary after the expected duration with little motion."""
    if after < WINDOW or after % PERIOD:
        raise ValueError("Expected a full aligned history")
    for stop in range(after, len(history) + 1, PERIOD):
        block = history[stop - WINDOW : stop : 8].reshape(-1, 2, 7)
        if np.ptp(block[:, :, :6], axis=0).max() < SPREAD:
            return stop
    return None


def delta(x, y):
    v = x - y
    return np.arctan2(np.sin(v), np.cos(v))


def segment(sequence):
    """Return the first action in the final contiguous gripper mode."""
    mode = sequence[:, 6::7] < 0.5
    mismatch = np.flatnonzero((mode != mode[-1]).any(1))
    return int(mismatch[-1] + 1) if len(mismatch) else 0


def resample(path, steps):
    xp = np.linspace(0, 1, len(path))
    t = np.linspace(0, 1, steps + 1)[1:]
    return np.column_stack([np.interp(t, xp, v) for v in path.T]).astype(np.float32)


class Completion:
    """Only demonstrations in the training split contribute to the index."""

    def __init__(self, cache=Path("cache/rt50")):
        meta = read(cache / "index.json")
        self.data = np.load(cache / "controls.npy", mmap_mode="r")
        self.episodes = {t: [] for t in meta["tasks"]}
        for e in meta["episodes"]:
            if e["id"] % 20 != 19:
                self.episodes[e["task"]].append(e)
        self.due = {
            k: max(WINDOW, deadline([e["frames"] for e in v]))
            for k, v in self.episodes.items()
        }
        self.index = {}

    def table(self, skill):
        if skill in self.index:
            return self.index[skill]
        entries = []
        for e in self.episodes[skill]:
            i = e["start"]
            block = self.data[i : i + e["n"]]
            end = block[-1, 14:-2].reshape(24, 14)[int(block[-1, -2]) - 1]
            trajectory = np.vstack([block[:, :14], end])
            group = trajectory[segment(trajectory) :]
            embedded = coordinates(group)
            entries.append((e["id"], group, embedded))
        self.index[skill] = entries
        return entries

    def plan(self, skill, history):
        group = history[segment(history) :]
        current = history[-1]
        key = coordinates(np.stack([group[0], current]))
        motion = []
        for i, table, x in self.table(skill):
            if not np.array_equal(table[-1, 6::7] < 0.5, current[6::7] < 0.5):
                continue
            distances = np.square(x - key[1]).sum(-1)
            nearest = int(np.argmin(distances))
            cost = float(distances[nearest] + np.square(x[0] - key[0]).sum())
            motion.append((cost, i, table, nearest))
        if len(motion) < NEIGHBORS:
            return None
        chosen = sorted(motion, key=lambda x: x[:2])[:NEIGHBORS]
        # Align the start of the final contact, then transfer only the remaining arc.
        progress = []
        for _, _, table, k in chosen:
            shift = delta(table[k:], table[k])
            progress.append(resample(shift, WINDOW))
        shift = np.median(np.stack(progress), axis=0)
        shift[:, 6::7] = 0.0
        if np.abs(shift).max() > 1.2:
            return None
        return np.asarray(current + shift, np.float32)


def correction(sequence, center):
    """Reacquire a just released contact or reapproach a closed one, with corrected yaw."""
    q = sequence[-1]
    stable = q[6::7] < 0.5
    # Only arms that moved significantly during the attempt are eligible.
    arms = np.ptp(sequence.reshape(-1, 2, 7)[:, :, :6], axis=0).max(1) > 0.2
    points = [q.copy()]
    before = q.copy()
    for arm in np.flatnonzero(arms):
        ix = slice(7 * arm, 7 * arm + 6)
        g = 7 * arm + 6
        if stable[arm]:
            # Approach once more from a nearby pose along the last observed route.
            near = np.flatnonzero(np.abs(delta(sequence[:, ix], q[ix])).max(1) > 0.25)
            if len(near):
                before[ix] = sequence[near[-1], ix]
        elif (sequence[:, g] < 0.25).any():
            before[g] = 0.0
    points.append(before)
    for scale in (1.0, 2.0, 0.0):
        goal = q.copy()
        goal[::7] -= scale * center * arms
        goal[6::7] = before[6::7]
        points.append(goal)
        if not stable[arms].all():
            opened = goal.copy()
            opened[6::7] = q[6::7]
            points.append(opened)
    return resample(np.stack(points), WINDOW)


def choose(bank, skill, history, bias):
    """Transfer a remaining contact arc if available. Otherwise repeat local contact."""
    residual = bank.plan(skill, history)
    if residual is not None and np.abs(residual - history[-1]).max() > MINIMUM:
        return "continuation", residual
    return "reacquire", correction(history, bias[-1])
