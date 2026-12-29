"""Counterfactual changes to phase conditioning on the old controls. Only for diagnosis."""

import argparse
from pathlib import Path
import numpy as np

from ..large.evaluate import run
from ..robotwin.policy_client import worker
from ..robotwin.probe import probe
from ..robotwin.simulator import init
from .evaluate import read, record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    a = parser.parse_args()
    model = Path("runs/rt50/checkpoints/epoch-0057").resolve()
    pilot = Path("runs/rt").resolve()
    out = Path("runs/transfer/eval/diagnostic").resolve()
    seed = a.seed
    control = read(
        Path("runs/rt50/eval/matched/epoch-0057") / f"grab_roller-{seed}.json"
    )

    def takeover(env, reference, reset, positive, missed, base):
        if reference != control["reference"]:
            raise ValueError("Changed intervention")
        for treatment in ("masked", "oracle"):
            for name, snap in (("normal", positive), ("miss", missed)):
                stem = out / treatment / f"grab_roller-{seed}-{name}"
                stem.parent.mkdir(parents=True, exist_ok=True)
                _, _, initial = reset(snap)
                if initial != reference[name]:
                    raise ValueError("Invalid reset")

                def send(x):
                    return request(
                        f"{treatment}|{name}|{x}" if isinstance(x, str) else x
                    )

                row, cmd, frames = run(
                    env,
                    send,
                    control["instruction"],
                    control["weights"],
                    budget=reference["budget"],
                )
                if not np.isfinite(cmd).all():
                    raise ValueError("Bad command")
                row.update(
                    seed=seed,
                    task="grab_roller",
                    branch=name,
                    initial=initial,
                    treatment=treatment,
                )
                record(stem, row, cmd, frames)

    init()
    with worker(model, ablation=True) as request:
        probe(pilot, "grab_roller", seed, True, takeover=takeover)


if __name__ == "__main__":
    main()
