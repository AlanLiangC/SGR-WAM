"""Isaac must initialize before importing torch, the model or RoboDojo sensors."""

import argparse
import json
import os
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


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode", choices=["reset", "probe", "rollout", "fitcheck", "snapshot"]
    )
    p.add_argument("--demo", type=int, help="Training episode number for fitcheck")
    p.add_argument("--cases", nargs="+", default=["expert", "trained"])
    p.add_argument("--models", type=Path, default=Path("runs/fit_check/models"))
    p.add_argument("--task", required=True)
    p.add_argument("--base", type=Path, default=Path("cache/loop-dense"))
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/reactive"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True, choices=(0, 1, 2))
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument(
        "--variants", nargs="+", choices=("full", "ungated", "chunk"), default=["full"]
    )
    p.add_argument("--lag", type=int, default=0, help="Also run paired actuator delays")
    args = p.parse_args()
    if (
        not args.task.isidentifier()
        or min(args.count, args.batch) < 1
        or min(args.start, args.lag) < 0
    ):
        p.error("Invalid range")
    if args.mode != "rollout" and args.lag:
        p.error("Delay tests are for full rollouts")
    if (args.mode == "reset" and args.seed == 2) or (
        args.mode == "probe" and args.seed == 0
    ):
        p.error("Keep train and test separate")
    if args.mode == "snapshot":
        if args.demo is None:
            p.error("A source command stream requires --demo")
        args.batch, args.count = 1, 1
    elif args.mode == "fitcheck":
        if args.demo is None or not all(x.isidentifier() for x in args.cases):
            p.error("Need a training --demo and valid --cases")
        args.count, args.batch = 1, len(args.cases)
    for name in ("base", "out", "checkpoint", "models"):
        setattr(args, name, getattr(args, name).resolve())
    return args


def jobs_for(args):
    layouts = range(args.start, args.start + args.count)
    if args.mode == "snapshot":
        modes = ["snapshot"]
    elif args.mode == "fitcheck":
        modes = args.cases
    elif args.mode == "reset":
        modes = ["normal_continue", "miss_continue", "miss_retry", "open_retry"]
    elif args.mode == "probe":
        modes = [
            f"{cond}_{v}" for cond in ("normal", "miss", "open") for v in args.variants
        ]
    else:
        modes = args.variants
    return list(product(layouts, modes, (0, args.lag) if args.lag else (0,)))


def location(args, job):
    n, variant, delay = job
    return args.out / args.task / f"s{args.seed}_l{n:03}_{variant}_d{delay}.json"


def write(args, job, data):
    path = location(args, job)
    path.parent.mkdir(exist_ok=True, parents=True)
    n, variant, delay = job
    payload = dict(
        task=args.task,
        seed=args.seed,
        layout=n,
        variant=variant,
        delay=delay,
        mode=args.mode,
        **data,
    )
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)
    print("Recorded", path.name, flush=True)


def main():
    args = parse()
    jobs = jobs_for(args)
    if len(set(jobs)) != len(jobs) or len(jobs) % args.batch:
        raise ValueError("Need distinct jobs and an integral number of batches")
    if any(location(args, j).exists() for j in jobs):
        raise FileExistsError("Use an empty destination or a disjoint layout range")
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
    from src.eval_client import main as client

    # isort: split
    from src.eval_client import eval_env

    create = client.create_eval_env
    dense = args.mode != "rollout"
    bundle = None
    if args.mode not in ("reset", "snapshot"):
        from ..policy import Bundle

        bundle = Bundle(args.checkpoint, "cuda:0")
    ids = list(range(len(jobs))) if dense else [j[0] for j in jobs]

    def setup(*params, **kwargs):
        env = create(*params, **kwargs)
        manager = env.seed_manager
        if args.mode == "snapshot":
            from .snapshot import SnapshotBatch

            reset = SnapshotBatch(args, manager, jobs)
        elif args.mode == "fitcheck":
            from .fitcheck import FitBatch

            reset = FitBatch(args, manager, jobs)
        elif dense:
            from .reset import ResetBatch

            reset = ResetBatch(args, manager, jobs)
        elif not set(ids) <= set(manager.seed_list):
            raise ValueError("Missing original layout")
        manager.seed_list, manager.st_idx, manager.ed_idx = ids, 0, len(ids)

        def run():
            env.run_reward()
            if hasattr(env, "get_score"):
                env.get_score()
            span = slice(manager.idx - args.batch, manager.idx)
            if env.unstable_envs or ids[span] != env.env_seeds:
                raise RuntimeError(f"Invalid seeds {env.env_seeds}")
            if dense:
                reset.run(env, jobs[span], bundle)
            else:
                from .rollout import episodes

                episodes(env, args, bundle, jobs[span])

        def fail(error):
            raise error

        env.run_eval = run
        env.record_batch_failure = fail
        return env

    eval_env.WsModelClient = LocalClient
    client.create_eval_env = setup
    client._eval_batch_from_deploy = lambda _: True
    client.main()
    for j in jobs:
        if not location(args, j).is_file():
            raise RuntimeError(f"Incomplete run {j}")
    print(f"Finished {len(jobs)} {args.mode} episodes")


if __name__ == "__main__":
    main()
