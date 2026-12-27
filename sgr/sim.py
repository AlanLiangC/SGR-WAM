"""RoboDojo worker for collecting interventions and paired local policy evaluation.

This entry point is launched with the same Kit flags as the native client.
Run via scripts/sim.sh. No changes to installed simulator or benchmark code.
"""

import argparse
import json
import os
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("collect", "eval", "anchors", "fresh", "reference"))
    p.add_argument("output", type=Path, help="absolute or relative to SGR-WAM")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--policy", default="open")
    p.add_argument("--fault", default="none")
    p.add_argument("--video", action="store_true")
    p.add_argument("--views", type=int, default=2, help="renders per randomized contact example")
    p.add_argument("--checkpoint", type=Path)
    args = p.parse_args(json.loads(os.environ["SGR_SIM_ARGS"]))
    if args.count < 1 or args.start < 0 or args.views < 1:
        p.error("invalid layout range")
    args.output = ROOT / args.output
    if args.checkpoint:
        args.checkpoint = ROOT / args.checkpoint
    if args.mode == "collect" and args.fault == "none":
        args.fault = "delay"
    args.output.mkdir(parents=True, exist_ok=True)
    return args


class LocalClient:
    def __init__(self, **kwargs):
        pass

    def call(self, func_name):
        if func_name != "reset":
            raise ValueError(func_name)


def main():
    opts = arguments()
    import faulthandler
    import signal

    faulthandler.register(signal.SIGUSR2)
    # main constructs the Isaac Kit app. Importing eval_env before it tries
    # to load simulator plugins that have not been initialized yet.
    from src.eval_client import main as client
    # isort: split
    from src.eval_client import eval_env
    from sgr.rollout import collect, evaluate, random_scene

    create = client.create_eval_env
    ids = list(range(opts.start, opts.start + opts.count))
    if opts.mode in ("eval", "reference"):
        from random import Random

        conditions = list(product(opts.policy.split(","), opts.fault.split(",")))
        if len(conditions) != len(set(conditions)):
            raise ValueError("Duplicated condition")
        opts.jobs = []
        for layout in ids:
            perm = conditions.copy()
            Random(3910 + layout + 1000 * client.args_cli.seed).shuffle(perm)
            opts.jobs.extend((layout, *condition) for condition in perm)
        ids = [layout for layout, _, _ in opts.jobs]
    if len(ids) % client.args_cli.num_envs:
        raise ValueError("Use a multiple of BATCH")
    if opts.mode == "eval" and not opts.checkpoint:
        raise ValueError("Pass --checkpoint to evaluate")
    if opts.mode == "anchors":
        ids = ids[: client.args_cli.num_envs]
    os.environ["EVAL_NUM"] = str(len(ids))

    def setup(*args, **kwargs):
        env = create(*args, **kwargs)
        manager = env.seed_manager
        if opts.mode in ("collect", "anchors", "fresh"):
            template = manager.get_seed_scene_info(0)

            def scene(index):
                key = (10_000 + index) * 4 if opts.mode == "fresh" else index
                return random_scene(template, key)

            manager.get_seed_scene_info = scene
        elif not set(ids) <= set(manager.seed_list):
            raise ValueError("Missing layouts")
        manager.seed_list, manager.st_idx, manager.ed_idx = ids, 0, len(ids)

        def run():
            env.run_reward()
            env.get_score()
            if env.unstable_envs and opts.mode != "fresh":
                raise RuntimeError(f"Unstable reset for {env.env_seeds}: {env.unstable_envs}")
            if opts.mode in ("anchors", "fresh"):
                from sgr.anchor_data import capture

                capture(env, opts, template)
            elif opts.mode == "reference":
                from sgr.reference import episodes

                episodes(env, opts)
            else:
                (collect if opts.mode == "collect" else evaluate)(env, opts)
            # This is a finite local queue. Do not submit the interventions
            # or truncated training episodes to the official results store.

        env.run_eval = run

        def fail(error):
            raise error

        env.record_batch_failure = fail
        return env

    if opts.mode != "reference":
        eval_env.WsModelClient = LocalClient
    elif os.getenv("REFERENCE") != "FastWAM":
        raise ValueError("Set REFERENCE=FastWAM and PORT to a running local FastWAM server")
    client.create_eval_env = setup
    client._eval_batch_from_deploy = lambda _: True
    client.main()


if __name__ == "__main__":
    main()
