"""Native RoboTwin process. Keep the policy blind to task names, seeds and judges."""

import argparse
import os
import subprocess
from multiprocessing.connection import Connection
from pathlib import Path

from ..e2e import RUN, read
from ..e2e.sim import build_native, case, jobs, play
from ..robotwin.simulator import init
from . import CONF


def worker(root, rank, world, panel, log, *, tag=None, conn=None):
    env = os.environ.copy()
    for k in list(env):
        if k.startswith(("TORCHELASTIC_", "NCCL_")) or k in (
            "LOCAL_RANK",
            "RANK",
            "MASTER_ADDR",
            "MASTER_PORT",
            "WORLD_SIZE",
        ):
            del env[k]
    project = Path.cwd()
    env.update(
        PYTHONPATH=f"{project}:{project.parent / 'RoboDojo_AL'}",
        CUDA_VISIBLE_DEVICES=os.environ["CUDA_VISIBLE_DEVICES"].split(",")[rank],
        PYOPENGL_PLATFORM="egl",
        SGR_ROOT=str(project),
        SGR_RUN=str(root.resolve()),
    )
    args = [
        env["ROBOTWIN_PYTHON"],
        "-u",
        "-m",
        "sgr.streams.simulator",
        panel,
        str(rank),
        str(world),
    ]
    if conn is not None:
        args.extend(["--pipe", str(conn.fileno()), "--tag", tag])
    return subprocess.Popen(
        args,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        pass_fds=() if conn is None else (conn.fileno(),),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("monitor", "heldout"))
    parser.add_argument("rank", type=int)
    parser.add_argument("world", type=int)
    parser.add_argument("--pipe", type=int)
    parser.add_argument("--tag")
    args = parser.parse_args()
    root, robot = RUN.resolve(), None
    cases = jobs(read(CONF), args.panel)
    init()
    if args.pipe is None:
        for job in cases[args.rank :: args.world]:
            robot = build_native(root, job, robot)
        return

    by_name = {case(job): job for job in cases}
    with Connection(args.pipe) as conn:
        assigned = conn.recv()
        if len(assigned) != len(set(assigned)):
            raise ValueError("Repeated case")

        def request(message):
            conn.send(("policy", message))
            return conn.recv()

        for key in assigned:
            job = by_name[key]
            robot = play(root, job, args.tag, request, robot)
            conn.send(("case", key))
        conn.send(("done", len(assigned)))


if __name__ == "__main__":
    main()
