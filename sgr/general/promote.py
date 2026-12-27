"""Install one complete joint model, with its validated sampling scale, for local evaluation."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile

from .data import index
from .policy import Bundle, digest


def promote(checkpoint, data, validation, out):
    model = Bundle(checkpoint, "cpu")
    info = model.info
    if (
        info["mode"] != "joint"
        or info["config"]["critic"] != "full"
        or info["data_hash"] != digest(data / "index.json")
    ):
        raise ValueError("Expected a joint model and the matching data manifest")
    record = json.loads(validation.read_text())
    if (
        record["sha256"] != info["weights_sha256"]
        or record["period"] != 6
        or not record["n"]
    ):
        raise ValueError("Use the sampling report for this model")
    counts = {}
    entries = index(data)["episodes"]
    for task in sorted(set(info["tasks"]) - set(info["holdout"])):
        episodes = [e for e in entries if e["task"] == task and e["split"] == "train"]
        positives = sum(e["positive"] for e in episodes)
        negatives = sum(len(e["observed"]) - e["positive"] for e in episodes)
        if min(positives, negatives) <= 0:
            raise ValueError(f"Missing outcome contrast for {task}")
        counts[task] = dict(positive=positives, negative=negatives)
    info.update(noise_scale=record["selected"], outcomes=counts)
    if out.exists():
        raise FileExistsError(f"{out} already exists. Choose an unused destination.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        target = Path(temp) / "export"
        shutil.copytree(checkpoint, target)
        shutil.copy2(validation, target / "sampling.json")
        (target / "policy.json").write_text(
            json.dumps(info, indent=2, allow_nan=False) + "\n"
        )
        Bundle(target, "cpu")
        target.rename(out)
    print(out, info["weights_sha256"], counts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("checkpoint", "data", "validation", "out"):
        p.add_argument("--" + opt, type=Path, required=True)
    promote(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
