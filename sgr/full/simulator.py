"""Native RoboTwin in its own Python. Send only the cameras and qpos for inference."""

import hashlib
import os
import sys
import traceback
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np


def identity(obs):
    # Same quantization and actor order as the source ledger's worker.initial.
    x = np.r_[obs["state"], obs["scene_state"]]
    if not np.isfinite(x).all():
        raise ValueError("Non-finite initial state")
    return hashlib.sha256(np.rint(x * 1e4).astype("<i8").tobytes()).hexdigest()


def reset(sim, case):
    cfg = dict(
        task=case["task"],
        suite=case["suite"],
        trial=case["trial"],
        scene_seed=case["scene_seed"],
        fixed_prompt=case["instruction"],
        instruction="unseen",
        fast_eval=True,
        dev=False,
    )
    # Reuse the validated start and skip the unused expert GPU planner. Never
    # use fast_eval's lower-frequency judge when the policy is in control.
    obs = sim.reset(cfg)
    sim.fast_eval = False
    if (
        any(obs[k] != case[k] for k in ("scene_seed", "instruction", "limit"))
        or identity(obs) != case["initial_hash"]
        or sim.env.take_action_cnt
        or sim.env.eval_success
    ):
        raise ValueError(
            f"Wrong opening: {case['task']} {case['suite']} {case['trial']}"
        )
    return obs


def serve(link):
    import cv2
    from nomoswam.evaluation.simulator import RoboTwin
    from ..large.vision import compose

    cv2.setNumThreads(1)
    sim = RoboTwin(Path(os.environ["ROBOTWIN_ROOT"]).resolve())
    try:
        while (case := link.recv()) is not None:
            obs = reset(sim, case)
            steps = 0
            while True:
                link.send(("obs", compose(obs["images"]), obs["state"]))
                actions = link.recv()
                if actions is None:
                    return
                if actions.shape != (8, 14) or not np.isfinite(actions).all():
                    raise ValueError("Invalid action")
                actions = actions[: case["limit"] - steps]
                obs = sim.advance({"actions": actions, "stride": 8})
                steps += int(obs["executed"])
                if steps != sim.env.take_action_cnt:
                    raise RuntimeError("Incorrect simulator step")
                if obs["done"]:
                    if not obs["success"] and steps != case["limit"]:
                        raise RuntimeError("Premature termination")
                    link.send(("done", steps, bool(obs["success"])))
                    break
                if steps % 8 or steps >= case["limit"]:
                    raise RuntimeError("Invalid stream cadence")
    finally:
        sim.close()


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as pipe:
        try:
            serve(pipe)
        except (BrokenPipeError, EOFError):
            pass
        except Exception:
            pipe.send(("error", traceback.format_exc()))
            raise
