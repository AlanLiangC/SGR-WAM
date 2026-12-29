"""Repeat the original 50 starts with the live pointer capped at the last release query."""

import argparse
from pathlib import Path

from ..robotwin.policy_client import worker
from ..robotwin.simulator import init
from ..transfer.evaluate import done, full, read


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("runs/feedback/diagnostic"))
    args = p.parse_args()
    model = Path("runs/rt50/checkpoints/epoch-0057").resolve()
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    sha = read(model / "policy.json")["weights_sha256"]
    controls = sorted(Path("runs/rt50/eval/final/epoch-0057").resolve().glob("*.json"))
    if len(controls) != 50:
        raise ValueError("Expected the 50 original starts")
    init()
    robot = None
    with worker(model, ablation=True) as request:

        def send(x):
            return request(f"cap|full|{x}" if isinstance(x, str) else x)

        for path in controls[args.shard :: args.world]:
            if not done(out / path.stem, sha):
                print("Testing", path.stem, flush=True)
                robot = full(out, path, send, sha, robot)


if __name__ == "__main__":
    main()
