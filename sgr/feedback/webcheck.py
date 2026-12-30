"""Use the real workbench entry point and compare a fresh interactive run to the batch."""

import argparse
import os
import subprocess
from pathlib import Path

import numpy as np

from ..robotwin.scene import save, sha
from . import manifest_hash
from .deployment import manifest
from .scenes import read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="store_true",
        help="Create the interactive trial before completing the batch.",
    )
    parser.add_argument(
        "--episode",
        default="move_stapler_pad-1300200",
        help="Development example with both the correction and a retry.",
    )
    args = parser.parse_args()
    root = Path("runs/completion").resolve()
    src = Path("runs/native/eval/calibrated")
    if Path(args.episode).name != args.episode or not args.episode.endswith(
        ("1300000", "1300100", "1300200", "1300300")
    ):
        raise ValueError("Select an archived development start")
    ref = read(src / (args.episode + ".json"))
    model = read(root / "policy.json")
    if manifest(Path.cwd()) != model:
        raise ValueError("Changed policy")
    folder = root / "webcheck" / args.episode
    folder.mkdir(parents=True, exist_ok=True)
    config = {
        "task": ref["task"],
        "seed": ref["seed"],
        "episodes": 1,
        "benchmark": "RoboTwin",
        "suite": "demo_clean",
        "policy": "sgr_spatial",
    }
    if not (folder / "1.json").exists():
        save(folder / "config.json", config)
        subprocess.run(
            ["bash", "scripts/rt50_web.sh", str(root)],
            check=True,
            env=dict(os.environ, EVAL_WEB_DIR=str(folder)),
        )
    result = read(folder / "1.json")
    u = np.load(folder / "1.npy")
    if (
        read(folder / "config.json") != config
        or result["weights"] != model["weights_sha256"]
        or result["opening"] != "direct"
        or result["first_rgb"] != ref["rgb"]
        or sha(u.tobytes()) != result["commands"]
        or any(result[k] != ref[k] for k in ("seed", "task", "instruction", "limit"))
        or (folder / "1.mp4").stat().st_size < 1000
        or not (folder / "live.jpg").is_file()
    ):
        raise ValueError("Changed interactive conditions")
    print(
        "Interactive",
        result["task"],
        result["seed"],
        result["success"],
        result["steps"],
        result["commands"],
    )
    if args.run:
        return
    trial = read(root / "eval/full" / (args.episode + ".json"))
    report = read(root / "report.json")
    if (
        report["policy"] != manifest_hash(model)
        or trial["signature"] != report["policy"]
        or report["combined"]["n"] != 800
        or any(trial[k] != result[k] for k in ("steps", "success", "commands"))
        or [e["step"] for e in result["events"] if e["retry"]] != [trial["at"]]
        or len(read(folder / "decisions.json")) != len(trial["events"])
    ):
        raise ValueError("Workbench and paired control differ")
    save(
        root / "selected.json",
        {
            "manifest": sha((root / "policy.json").read_bytes()),
            "weights": model["weights_sha256"],
            "verified": args.episode,
            "commands": trial["commands"],
            "results": manifest_hash(report),
        },
    )
    print("Web replay matched every command.")


if __name__ == "__main__":
    main()
