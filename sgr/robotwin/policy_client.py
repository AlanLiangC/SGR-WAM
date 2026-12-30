"""Send only policy-visible observations across the simulator/trainer environment boundary."""

import json
import os
import subprocess
from contextlib import contextmanager
from multiprocessing import Pipe
from pathlib import Path

import numpy as np

from .scene import measure_reset, physical, save, sha
from .simulator import observe


@contextmanager
def worker(model, *, ablation=False):
    path = Path(model) / "policy.json"
    manifest = json.loads(path.read_text()) if path.is_file() else {}
    spatial = manifest.get("format") == "sgr-completion-v1"
    e2e = manifest.get("format") == "sgr-e2e-1"
    feedback = (
        spatial
        or e2e
        or manifest.get("format")
        in {
            "sgr-feedback-v3",
            "sgr-feedback-v4",
            "sgr-feedback-v5",
        }
    )
    if feedback and ablation:
        raise ValueError("The slot ablation only applies to the original SGR model")
    channel, child = Pipe()
    if e2e:
        command = [
            "bash",
            "-c",
            'source scripts/e2e_env.sh; exec python -u -m sgr.e2e.deploy "$@"',
            "policy",
            str(model),
            str(child.fileno()),
        ]
    elif feedback:
        command = [
            "bash",
            "scripts/feedback_wam.sh",
            "policy",
            *([] if spatial else ["--model", str(model)]),
            "--fd",
            str(child.fileno()),
        ]
    else:
        command = [
            "bash",
            "-c",
            'source scripts/env.sh; exec python -u -m "$@"',
            "policy",
            "sgr.transfer.ablate" if ablation else "sgr.robotwin.inference",
            str(child.fileno()),
            str(model),
        ]
    proc = subprocess.Popen(
        command, cwd=os.environ["SGR_ROOT"], pass_fds=(child.fileno(),)
    )
    child.close()

    def request(x):
        channel.send(x)
        if not channel.poll(360 if feedback else 120):
            raise TimeoutError("No policy response")
        return channel.recv()

    try:
        if spatial:
            from ..feedback.deployment import Live

            yield Live(request, manifest)
        else:
            yield request
    finally:
        if proc.poll() is None:
            try:
                channel.send(None)
                proc.wait(10)
            except (OSError, subprocess.TimeoutExpired):
                proc.kill()
                proc.wait()
        channel.close()


def run(
    env, folder, request, mode, weights, record, start, initial, demo, playback=None
):
    fresh, q = measure_reset(env, start, initial)
    measured = physical(env)
    first = demo["rgb"][0] if mode == "snapshot" else fresh
    frames, states, actions, events = [], [], [], []
    if playback is None and request(record["instruction"]) != weights:
        raise ValueError("Incorrect policy loaded")
    while not env.eval_success and env.take_action_cnt < env.step_lim:
        t = len(actions)
        if playback is None:
            if t % 4 == 0:
                rgb, joints = (first, q) if not t else observe(env)
                frames.append(rgb)
                states.append(joints)
                pred, event = request((rgb, joints))
                events.append(event)
            a = pred[t % 4]
        else:
            a = playback[min(t, len(playback) - 1)]
        actions.append(a.copy())
        env.take_action(a, action_type="qpos")
    if len(actions) != env.take_action_cnt:
        raise ValueError("Inconsistent control count")
    np.savez(
        folder / (mode + ".npz"),
        action=actions,
        rgb=frames,
        q=states,
        fresh=fresh,
        **{"reset_" + k: v for k, v in measured.items()},
    )
    row = {
        "mode": mode,
        "steps": len(actions),
        "success": bool(env.eval_success),
        "decisions": len(events),
        "checkpoint": weights,
        "trace_sha256": record["trace_sha256"],
        "initial": record["initial"],
        "advances": [e["step"] for e in events if e["advanced"]],
        "render_mae": float(np.abs(fresh.astype(float) - demo["rgb"][0]).mean()),
    }
    if playback is None:
        row["input_rgb_sha256"] = sha(first.tobytes())
        if len(states) > 1:
            row["q4_max"] = float(np.abs(states[1] - demo["q"][4]).max())
    save(folder / (mode + ".json"), row)
    print(
        "Closed-loop result",
        mode,
        record["task"],
        record["seed"],
        row["steps"],
        row["success"],
        flush=True,
    )


def evaluate(env, root, model, record, start, initial, demo, args):
    info = json.loads((model / "policy.json").read_text())
    weights = info["weights_sha256"]
    if sha((model / "policy.safetensors").read_bytes()) != weights:
        raise ValueError("Checkpoint has changed")
    variant = "observed" if "closing_only" in info["training"] else "joint"
    if "contact_pairs" in info["training"]:
        variant = "contact"
    folder = root / ("fit" if args.fit else variant)
    folder.mkdir(exist_ok=False)
    if args.fit and (
        info["trace_sha256"] != record["trace_sha256"]
        or info["fit_demo"] != [record["task"], f"episode_{record['seed']:07}"]
    ):
        raise ValueError("Wrong expert trace for this scene")
    with worker(model) as request:
        for mode in ("snapshot", "fresh") if args.fit else ("fresh",):
            run(env, folder, request, mode, weights, record, start, initial, demo)
        if args.fit:
            with np.load(model / "after.npz") as z:
                np.testing.assert_array_equal(z["target"], demo["action"])
                np.testing.assert_array_equal(z["q"], demo["q"])
                run(
                    env,
                    folder,
                    request,
                    "playback",
                    weights,
                    record,
                    start,
                    initial,
                    demo,
                    playback=z["action"],
                )
