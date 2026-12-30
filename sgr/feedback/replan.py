"""Paired observation intervention after an identical 24-command prefix."""

import time

import numpy as np

from ..robotwin.scene import sha

TAGS = ("early", "stale", "refresh", "held")
LIVE = ("early", "refresh")
MATCH = ("refresh", "held")


def continuation(request, prefix, task, tag, source):
    if tag not in TAGS or prefix.shape != (24, 14) or not np.isfinite(prefix).all():
        raise ValueError("Invalid intervention")
    offset = 0
    initial = None
    commands = prefix
    handoff = 48 if tag in MATCH else 24

    def act(x):
        nonlocal offset, initial, commands
        if isinstance(x, str):
            return request({"prompt": x, "offset": handoff})
        step = offset
        offset += 8
        rgb, q = x
        if step == 0:
            initial = rgb.copy()
        audit = {}
        if step == 24:
            image = rgb if tag in LIVE else initial
            audit = {
                "observed_rgb": sha(rgb.tobytes()),
                "input_rgb": sha(image.tobytes()),
                "observed_q": sha(q.tobytes()),
            }
            if tag in MATCH:
                start = time.monotonic()
                commands, size = request(
                    {"refresh": task, "source": str(source), "rgb": image, "q": q}
                )
                if commands.shape != (24, 14) or not np.isfinite(commands).all():
                    raise ValueError("Invalid second segment")
                audit.update(
                    effective_demos=size,
                    second=sha(commands.tobytes()),
                    latency_ms=(time.monotonic() - start) * 1000,
                )
            else:
                x = (image, q)
        if step >= handoff:
            block, event = request(x)
            return block, {**event, **audit}
        i = step % 24
        return commands[i : i + 8], {
            "step": step,
            "retry": False,
            "proposed": False,
            "generated": True,
            "euler_steps": 0,
            "latency_ms": 0.0,
            **audit,
        }

    return act


def capture():
    """Re-render only the fixed first 24 steps for offline visual diagnostics."""
    import argparse
    import gc
    from pathlib import Path

    from ..robotwin.simulator import init, joints, observe
    from .scenes import actuate, raw, reopen

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/generation"))
    parser.add_argument("--root", type=Path, default=Path("runs/replan"))
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    source = args.source.resolve()
    out = args.root.resolve() / "frames"
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted((source / "scenes/generation").glob("*/*/scene.json"))
    init()
    robot = None
    for p in paths[args.shard :: args.world]:
        stem = f"{p.parent.parent.name}-{p.parent.name}"
        target = out / (stem + ".npz")
        if target.exists():
            continue
        cmd = np.load(source / "prefix/attention" / (stem + ".npy"))[:24]
        env, _ = reopen(p.parent, robot)
        try:
            for i, a in enumerate(cmd):
                if i % 8 == 0:
                    observe(env)
                actuate(env, a)
            observe(env)
            if env.take_action_cnt != 24 or env.eval_success:
                raise ValueError("Invalid capture point")
            with target.with_suffix(".part").open("wb") as f:
                np.savez(f, rgb=raw(env), q=joints(env), prefix=sha(cmd.tobytes()))
            target.with_suffix(".part").replace(target)
            robot = env.robot
        finally:
            env.close_env(clear_cache=True)
            del env
            gc.collect()


if __name__ == "__main__":
    capture()
