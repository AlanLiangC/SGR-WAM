"""One GPU and model, several independent asynchronous RoboTwin processes."""

import os
import subprocess
import sys
import time
from collections import deque
from multiprocessing import Pipe
from multiprocessing.connection import Connection, wait

import numpy as np

from . import key


class Lane:
    def __init__(self, number):
        self.number = number
        self.link, child = Pipe()
        env = dict(
            os.environ,
            PYOPENGL_PLATFORM="egl",
            MUJOCO_EGL_DEVICE_ID=os.environ["CUDA_VISIBLE_DEVICES"],
        )
        self.proc = subprocess.Popen(
            [
                env["ROBOTWIN_PYTHON"],
                "-u",
                "-m",
                "sgr.full.simulator",
                str(child.fileno()),
            ],
            env=env,
            pass_fds=(child.fileno(),),
        )
        child.close()
        self.case = None
        self.pending = None
        self.last = time.monotonic()

    def assign(self, case, engine):
        self.case = case
        self.last = time.monotonic()
        self.commands = []
        self.risks = []
        self.started = self.last
        self.link.send(case)
        self.stream = engine.reset(case["instruction"])

    def finish(self, steps, success):
        if len(self.commands) * 8 != self.stream.tick:
            raise RuntimeError("Wrong prediction count")
        row = dict(
            case=key(self.case),
            steps=steps,
            success=success,
            elapsed_s=round(time.monotonic() - self.started, 3),
            time=time.time(),
        )
        return (
            row,
            np.concatenate(self.commands)[:steps],
            np.array(self.risks, np.float32),
        )

    def close(self):
        self.link.close()
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


def verify(engine):
    """Check graph input replacement, cold start, carry and independent lane histories."""
    from pathlib import Path
    from ..e2e import read
    from ..large.vision import compose

    path = Path("runs/generation/scenes/generation/grab_roller/1280000")
    prompt = read(path / "scene.json")["instruction"]
    rgb = np.load(path / "rgb.npy")
    q = np.load(path / "initial.npz")["q"]
    obs = [(np.roll(rgb, 4 * i, 2), q + np.float32(i * 0.001)) for i in range(3)]
    policy = engine.policy
    expected = []
    for j in range(2):
        policy(prompt)
        expected.append([policy(pair)[0] for pair in obs[j:]])
    streams = [engine.reset(prompt), engine.reset(prompt)]
    for i, (image, current) in enumerate(obs):
        for j in range(min(i + 1, 2)):
            u, _ = engine.predict([(streams[j], compose(image), current)])
            np.testing.assert_allclose(u[0], expected[j][i - j], rtol=0, atol=1e-6)
    print("OneFlow matched reference on reset and interleaved transitions", flush=True)


def run(parent, count):
    import torch
    from ..deploy import load_policy
    from .inference import Engine

    torch.set_num_threads(1)
    lanes = {}
    try:
        parent.send(("stage", "loading"))
        policy = load_policy()
        engine = Engine(policy, batch=1)
        parent.send(("stage", "checking"))
        verify(engine)
        torch.cuda.empty_cache()
        for number in range(count):
            lanes[number] = Lane(number)
            parent.send(("ready", number))
        queue = deque()
        last_ping = 0
        while lanes:
            inputs = {s.link: s for s in lanes.values() if s.case and s.pending is None}
            for link in wait([parent, *inputs], timeout=0 if queue else 1):
                if link == parent:
                    number, case = parent.recv()
                    if case is None:
                        lanes.pop(number).close()
                    else:
                        # Only recycle at an episode boundary. Rendering assets
                        # can accumulate after hundreds of randomized resets.
                        if torch.cuda.mem_get_info()[0] < 6 * 2**30:
                            lanes[number].close()
                            lanes[number] = Lane(number)
                        lanes[number].assign(case, engine)
                    continue
                s = inputs[link]
                s.last = time.monotonic()
                try:
                    kind, *payload = link.recv()
                except (EOFError, ConnectionResetError):
                    kind, payload = "error", ["Simulator disconnected"]
                if kind == "error":
                    # The only retry is an infrastructure failure without a verdict.
                    # Never change the scene, prompt, or any completed result.
                    if getattr(s, "retry_case", None) == key(s.case):
                        raise RuntimeError(f"{key(s.case)}: {payload[0]}")
                    print("Rebuilding simulator for", key(s.case), payload[0], flush=True)
                    s.close()
                    replacement = lanes[s.number] = Lane(s.number)
                    replacement.retry_case = key(s.case)
                    replacement.assign(s.case, engine)
                    continue
                if kind == "done":
                    parent.send(("done", s.number, *s.finish(*payload)))
                    s.case = None
                    s.stream = None
                elif kind == "obs":
                    s.pending = (s.stream, *payload)
                    queue.append(s)
                else:
                    raise ValueError(kind)
            if queue:
                s = queue.popleft()
                controls, risks = engine.predict([s.pending])
                s.pending = None
                s.commands.append(controls[0])
                s.risks.append(risks[0])
                s.link.send(controls[0])
            now = time.monotonic()
            if now - last_ping > 2:
                active = {s.number: s.stream.tick for s in lanes.values() if s.case}
                parent.send(
                    ("progress", active, round(torch.cuda.mem_get_info()[0] / 2**20))
                )
                last_ping = now
                for s in lanes.values():
                    if s.case and now - s.last > 300:
                        raise TimeoutError(f"Stalled simulator {key(s.case)}")
        parent.send(("exit",))
    finally:
        for s in lanes.values():
            s.close()


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as channel:
        run(channel, int(sys.argv[2]))
