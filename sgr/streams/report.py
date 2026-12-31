"""Paired held-out reporting without pooling the two training directories."""

import argparse

from ..e2e import RUN, read, write
from ..e2e.report import compare, unique_first_frames
from . import NAMES, run_dir

TAGS = {
    "release": "control",
    "initialized": "heldout-initial",
    "no_semantic": "heldout-ablation",
    "trained": "heldout",
}


def aligned(reports):
    def key(r):
        return tuple(
            r[k] for k in ("task", "start", "seed", "instruction", "limit", "rgb")
        )

    sources = {}
    for name, report in reports.items():
        table = {key(r): r["success"] for r in report["records"]}
        if (
            not report["verified"]
            or report["panel"] != "heldout"
            or len(table) != report["total"]
            or len(table) != len(report["records"])
            or not table
            or sum(table.values()) != report["success"]
            or any(table.keys() != other.keys() for other in sources.values())
        ):
            raise ValueError("Unpaired held-out rollouts")
        sources[name] = table
    return [
        dict(
            task=k[0],
            start=k[1],
            seed=k[2],
            rgb=k[5],
            **{name: table[k] for name, table in sources.items()},
        )
        for k in next(iter(sources.values()))
    ]


def paired(rows, left, right):
    return {
        "all": compare(rows, left, right),
        "unique_first_frames": compare(unique_first_frames(rows), left, right),
    }


def results(scores):
    reports = {k: read(RUN / f"reports/{tag}.json") for k, tag in TAGS.items()}
    for k, report in reports.items():
        if any(report[col] != val for col, val in scores[k].items()):
            raise ValueError("Changed test evidence")
    rows = aligned(reports)
    out = {
        k: paired(rows, k, "trained") for k in ("release", "initialized", "no_semantic")
    }
    write(RUN / "comparison.json", {"against": out, "rows": rows})
    return out


def compare_runs():
    reports, inputs = {}, {}
    for name in NAMES:
        path = run_dir(name)
        done, run = read(path / "done.json"), read(path / "run.json")
        if done["key"] != run["key"] or done["architecture"] != name:
            raise ValueError(f"Inconsistent {name} run")
        report = reports[name] = read(path / "reports/heldout.json")
        if (
            report["weights"] != done["scores"]["trained"]["weights"]
            or report["step"] != done["selected"]
        ):
            raise ValueError("Wrong selected policy")
        meta = run["identity"]
        inputs[name] = (
            {
                k: meta[k]
                for k in ("data", "release", "priors", "panels", "fork_history")
            },
            {
                k: v
                for k, v in meta["config"].items()
                if k not in ("architecture", "solver")
            },
            run["plan"],
        )
    if inputs["react"] != inputs["oneflow"]:
        raise ValueError("Incomparable data, budget, or starting weights")
    rows = aligned(reports)
    return {"react_to_oneflow": paired(rows, "react", "oneflow"), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--both", action="store_true")
    if parser.parse_args().both:
        print(compare_runs()["react_to_oneflow"])
    else:
        print(results(read(RUN / "done.json")["scores"]))
