"""Post hoc replay at the historical risk threshold, separate from formal evaluation.

Disable only the current injected residual at every risk >= 0.5. An episode
cannot be affected before its first such observation. Verify every prefix.
"""

import argparse

import numpy as np
import torch

from sgr.e2e import RUN, read
from sgr.e2e.checkpoint import load_export
from sgr.e2e.evaluate import references
from sgr.e2e.sim import distribute
from sgr.feedback import manifest_hash
from sgr.streams import NAMES, config
from sgr.streams.bundle import experiment
from sgr.streams.evaluation import check_case, play
from sgr.streams.network import Model


LIMIT = 0.5
TAG = "diag-high-off"
CONTROL = "diag-local-on"


class HighOff(Model):
    def semantic_context(self, b, state):
        result = super().semantic_context(b, state)
        if result["fail"].numel() != 1:
            raise ValueError("Expected one simulator")
        if result["fail"].sigmoid().item() >= LIMIT:
            result["residual"] = torch.zeros_like(result["residual"])
        return result


def peaks(row):
    return [e["step"] for e in row["events"] if e["risk"] >= LIMIT]


def matched(current, control):
    row = read(current)
    replay = read(control)
    t = next(iter(peaks(row)), None)
    if any(
        row[k] != replay[k]
        for k in ("task", "start", "seed", "rgb", "initial", "instruction", "limit")
    ):
        raise ValueError(f"Changed start for {current.stem}")
    u, v = [np.load(f.with_suffix(".npy")) for f in (current, control)]
    n = min(len(u), len(v))
    delta = np.abs(u[:n] - v[:n]).max(-1)
    change = next(map(int, np.flatnonzero(delta)), None)

    def before(r):
        return [
            (e["step"], e["risk"]) for e in r["events"] if t is None or e["step"] <= t
        ]

    other = next(iter(peaks(replay)), None)
    ok = t == other and np.array_equal(u[:t], v[:t]) and before(row) == before(replay)
    if ok and t is None and row["success"] != replay["success"]:
        raise ValueError(f"Same commands but different outcome for {current.stem}")
    return dict(
        case=current.stem,
        task=row["task"],
        seed=row["seed"],
        first=t,
        replay_first=other,
        matched=ok,
        first_change=change,
        first_delta=float(delta[change]) if change is not None else None,
        full=row["success"],
        high_off=replay["success"],
        steps=[len(u), len(v)],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=NAMES)
    p.add_argument("rank", type=int)
    p.add_argument("world", type=int)
    p.add_argument(
        "--local-control",
        action="store_true",
        help="Replay the same subset without ever suppressing the residual",
    )
    args = p.parse_args()
    c = config(args.name)
    torch.cuda.set_device(args.rank)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda", args.rank)
    done = read(RUN / "done.json")
    _, key = experiment(c)
    if done["key"] != key or done["architecture"] != args.name:
        raise ValueError("Different run")
    refs, text = references(c, "heldout")
    base = RUN / "eval/heldout"
    tag = CONTROL if args.local_control else TAG
    out = RUN / "eval" / tag
    out.mkdir(parents=True, exist_ok=True)
    src = done["scores"]["trained"]["weights"]
    signature = (
        src
        if args.local_control
        else manifest_hash({"source": src, "zero_if_ge": LIMIT})
    )
    subset = {k: v for k, v in refs.items() if peaks(read(base / f"{k}.json"))}
    group = distribute(subset, args.world)[args.rank]
    print(group, flush=True)
    if not group:
        return
    model = (Model if args.local_control else HighOff)(device, c).eval()
    row = load_export(model, "best")
    if row["step"] != done["selected"] or row["key"] != key:
        raise ValueError("Wrong export")
    pending = []
    for k in group:
        check_case(model, "heldout", args.name, refs[k], base / f"{k}.json", src)
        if not (out / f"{k}.json").exists():
            pending.append(k)
    if pending:
        play(
            model,
            pending,
            refs,
            text,
            tag,
            "heldout",
            args.name,
            signature,
            args.rank,
            args.world,
        )
    for k in group:
        check_case(model, tag, args.name, refs[k], out / f"{k}.json", signature)
        current = (out if args.local_control else base) / f"{k}.json"
        result = matched(current, RUN / "eval" / TAG / f"{k}.json")
        print("Verified" if result["matched"] else "Excluded", result, flush=True)


if __name__ == "__main__":
    main()
