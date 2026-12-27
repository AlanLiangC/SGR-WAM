"""Run a finite RoboDojo queue with only the independent policy. Use scripts/general_sim.sh."""

import argparse
import json
import os
import random
import sys
from itertools import product
from pathlib import Path


class LocalClient:
    def __init__(self, **kwargs):
        pass

    def call(self, func_name):
        if func_name != "reset":
            raise ValueError(func_name)

    def close(self):
        pass


def jobs_for(args):
    if getattr(args, "replay", None):
        variants = ("match", "offset", "hold" if args.task == "push_T" else "open")
        if getattr(args, "recovery", False):
            modes = ("continue", "rank") if args.selector else ("continue", "retry")
            if getattr(args, "with_policy", False):
                modes += ("first", "guided")
            variants = tuple(
                f"{condition}_{mode}"
                for condition, mode in product(("normal", "miss"), modes)
            )
        return list(
            product(
                range(args.start, args.start + args.count),
                variants,
                [0],
            )
        )
    modes = ("first", "rank") if args.policy == "paired" else (args.policy,)
    lags = (0, args.lag) if args.lag else (0,)
    jobs = []
    for layout in range(args.start, args.start + args.count):
        options = list(product([layout], modes, lags))
        random.Random(456 + args.seed * 1000 + layout).shuffle(options)
        jobs.extend(options)
    return jobs


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["collect", "evaluate"])
    p.add_argument("--task", required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument(
        "--replay",
        type=Path,
        help="Training-only contact experiments using demonstration commands",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--with-policy",
        action="store_true",
        help="Also test the flow's own 24-step proposals on the recovery probe",
    )
    p.add_argument(
        "--recovery",
        action="store_true",
        help="Replay short-lift alternatives in the contact experiment",
    )
    p.add_argument(
        "--selector",
        type=Path,
        help="Use the trained verifier to choose between the two recorded alternatives",
    )
    p.add_argument("--seed", type=int, required=True, choices=[0, 1, 2])
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--policy", choices=["first", "rank", "paired"])
    p.add_argument(
        "--objective", choices=["native", "move", "lift", "progress"], default="native"
    )
    p.add_argument(
        "--max-blocks",
        type=int,
        default=0,
        help="Collect only this many complete windows, 0 for full episodes",
    )
    p.add_argument("--candidates", type=int, default=4)
    p.add_argument("--steps", type=int, default=6)
    p.add_argument(
        "--replan",
        type=int,
        default=6,
        help="Evaluation only. Collection executes the planned horizon.",
    )
    p.add_argument("--noise", type=int, default=0)
    p.add_argument(
        "--noise-scale",
        type=float,
        help="Override the deployment sampling standard deviation",
    )
    p.add_argument(
        "--lag",
        type=int,
        default=0,
        help="Also include a paired actuator delay, measured in steps",
    )
    p.add_argument(
        "--at", type=int, default=2, help="Zero-based block index for the delay"
    )
    args = p.parse_args()
    if args.max_blocks < 0 or (args.mode != "collect" and args.max_blocks):
        p.error("--max-blocks is only for collecting training prefixes")
    if (
        not args.task.isidentifier()
        or min(args.at, args.start, args.lag) < 0
        or min(args.count, args.candidates, args.batch, args.steps, args.replan) < 1
    ):
        p.error("Invalid task, count, execution period or delay")
    args.policy = args.policy or ("first" if args.mode == "collect" else "paired")
    args.out = args.out.resolve()
    if args.with_policy and not args.selector:
        p.error("--with-policy needs --selector and --recovery")
    if args.selector:
        if not args.recovery or args.seed == 0:
            p.error("--selector is for held-out --recovery fixtures")
        args.selector = args.selector.resolve()
    if args.recovery and (
        not args.replay
        or args.task not in ("deposit_coin", "insert_tubes", "stack_blocks")
    ):
        p.error("Recovery probe needs a grasping --replay")
    if args.replay:
        if (
            args.mode != "collect"
            or args.objective != "progress"
            or args.lag
            or args.max_blocks
        ):
            p.error(
                "Use collect --replay DATA --objective progress without lag or truncation"
            )
        args.replay = args.replay.resolve()
        return args
    args.checkpoint = args.checkpoint.resolve()
    info = json.loads((args.checkpoint / "policy.json").read_text())
    if args.policy != "first" and info["mode"] != "joint":
        p.error(
            "Outcome-guided evaluation requires a joint checkpoint. BC supports --policy first"
        )
    horizon = info["config"]["horizon"]
    period = horizon if args.mode == "collect" else args.replan
    if not args.lag < period <= horizon:
        p.error("Need lag < execution period <= horizon")
    return args


def main():
    args = parse()
    jobs = jobs_for(args)
    if len(jobs) % args.batch:
        raise ValueError(
            "Use a batch size that divides the number of conditions times layouts"
        )
    os.chdir(os.environ["DOJO_ROOT"])
    os.environ["EVAL_NUM"] = str(len(jobs))
    sys.argv = [
        sys.argv[0],
        "--task_name",
        args.task,
        "--env_cfg_type",
        "arx_x5",
        "--num_envs",
        str(args.batch),
        "--enable_cameras",
        "--headless",
        "--device_id",
        "0",
        "--kit_args",
        os.environ["SGR_KIT_ARGS"],
        "--policy_name",
        "demo_policy",
        "--port",
        "12345",
        "--host",
        "127.0.0.1",
        "--additional_info",
        "sgr_local",
        "--seed",
        str(args.seed),
    ]
    # Isaac Kit must be launched before importing the environment, torchvision or model.
    from src.eval_client import main as client

    # isort: split
    from src.eval_client import eval_env

    from .policy import Bundle
    from .rollout import episodes, locations

    create = client.create_eval_env
    bundle = None if args.replay else Bundle(args.checkpoint, "cuda:0")
    ids = list(range(len(jobs))) if args.replay else [job[0] for job in jobs]

    def setup(*params, **kwargs):
        env = create(*params, **kwargs)
        manager = env.seed_manager
        if args.replay:
            from .replay import Replay

            replay = Replay(args, manager, jobs)
        elif not set(ids) <= set(manager.seed_list):
            raise ValueError(
                "One or more layout ids are unavailable for this task and seed"
            )
        manager.seed_list, manager.st_idx, manager.ed_idx = ids, 0, len(ids)

        def run():
            env.run_reward()
            if hasattr(env, "get_score"):
                env.get_score()
            current = jobs[manager.idx - args.batch : manager.idx]
            if (
                env.unstable_envs
                or ids[manager.idx - args.batch : manager.idx] != env.env_seeds
            ):
                raise RuntimeError(
                    f"Unexpected layouts or unstable reset {env.env_seeds}"
                )
            if args.replay:
                replay.run(env, current)
            else:
                episodes(env, args, bundle, current)
            # No submission of local training interventions to the benchmark.

        def fail(error):
            raise error

        env.run_eval = run
        env.record_batch_failure = fail
        return env

    eval_env.WsModelClient = LocalClient
    client.create_eval_env = setup
    client._eval_batch_from_deploy = lambda _: True
    client.main()
    for job in jobs:
        stem, archive = locations(args, job)
        if not stem.exists() or (args.mode == "collect" and not archive.exists()):
            raise RuntimeError(f"Incomplete batch. Missing {stem}")
    print(f"Finished {len(jobs)} independent WAM episodes")


if __name__ == "__main__":
    main()
