"""Causal contact memory and experimental intervention. No simulator labels in memory."""

from collections import deque

import numpy as np

CLOSED = 0.18
RELEASE = 0.40
LOOKBACK = 24
PULSE = 16


def commit_length(q, proposal, stride, refresh):
    """Observe again just before a predicted new contact, never after peeking ahead."""
    if stride not in (8, 16, 24) or len(proposal) < stride:
        raise ValueError("Invalid receding horizon")
    if not refresh:
        return stride
    open_now = np.asarray(q)[6::7] > RELEASE
    close = (proposal[:stride, 6::7] < RELEASE) & open_now
    at = np.flatnonzero(close.any(1))
    return max(8, int(at[0]) // 8 * 8) if at.size else stride


class ContactMemory:
    """Keep one pre-contact pose for the current grasp. Never play the past suffix."""

    def __init__(self):
        self.prev = deque(maxlen=LOOKBACK)
        self.reference = None
        self.age = 0

    def observe(self, q):
        q = np.asarray(q, dtype=np.float32)
        self.active = q[6::7] < CLOSED
        if self.active.any() and self.reference is None:
            if len(self.prev) == LOOKBACK:
                self.reference = self.prev[0].copy()
            self.age = 0
        if q[6::7].min() > RELEASE:
            self.age = 0
            self.reference = None
        if self.reference is not None:
            self.age += 1
        self.prev.append(q.copy())


class Progress:
    """Detect long periods of inactivity in both recent and proposed motion."""

    def __init__(self, scale, span=8):
        self.scale = np.asarray(scale)
        self.history = deque(maxlen=span)

    def update(self, q, proposal):
        if proposal is None:
            self.history.clear()
            return None
        value = None
        if len(self.history) == self.history.maxlen:
            seq = np.stack([*self.history, proposal[-1]])
            value = float((np.abs((seq - q) / self.scale)).mean(1).max())
        self.history.append(np.asarray(q).copy())
        return value


class Pulse:
    """One 16-command loss of robot contacts at the first intended close, in simulation."""

    def __init__(self):
        self.start = None
        self.stop = None
        self.filters = []

    def before(self, env, step, cmd):
        if self.start is None and np.min(cmd[6::7]) < RELEASE:
            self.start = step
            arms = {env.robot.left_entity, env.robot.right_entity}
            self.filters = [
                (s, list(s.get_collision_groups()))
                for arm in arms
                for link in arm.get_links()
                for s in link.get_collision_shapes()
            ]
            if not self.filters:
                raise RuntimeError("Missing contact geometry")
            for shape, group in self.filters:
                shape.set_collision_groups([0, 0, group[2], group[3]])

    def after(self, step):
        if self.filters and step + 1 == self.start + PULSE:
            self.restore(step + 1)

    def restore(self, n):
        if not self.filters:
            return
        for shape, group in self.filters:
            shape.set_collision_groups(group)
            if list(shape.get_collision_groups()) != group:
                raise RuntimeError("Contact filter restoration failed")
        self.filters = []
        self.stop = n


class StuckOpen:
    """Held-out actuator fault. Keep contacts enabled and delay a close by 24 commands."""

    def __init__(self):
        self.start = None
        self.stop = None

    def apply(self, step, cmd):
        if self.start is None and np.min(cmd[6::7]) < RELEASE:
            self.start = step
        if self.start is None or step >= self.start + 24:
            return cmd
        actual = cmd.copy()
        jaws = actual[6::7]
        jaws[jaws < RELEASE] = 1.0
        self.stop = step + 1
        return actual
