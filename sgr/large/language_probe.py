"""Cross six roller instructions with the same verified paired physical interventions."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..robotwin.policy_client import worker
from ..robotwin.probe import probe
from ..robotwin.scene import heights, save
from ..robotwin.simulator import init
from .evaluate import run
from .replay import video


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/rt50"))
    p.add_argument("--pilot", type=Path, default=Path("runs/rt"))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument(
        "--model",
        type=Path,
        help="Alternate policy on exactly the original physical controls",
    )
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    root, pilot, seed = args.root.resolve(), args.pilot.resolve(), args.seed
    task = "grab_roller"
    model = root / json.loads((root / "best.json").read_text())["path"]
    info = json.loads((model / "policy.json").read_text())
    diagnostics = json.loads((root / "diagnostic.json").read_text())
    ep = diagnostics["epochs"][str(info["epoch"])]
    assert ep["weights"] == info["weights_sha256"]
    prompts = diagnostics["prompts"]
    training = {r["prompt"] for r in ep["cases"] if r["split"] == "train"}
    ids = ep["prompt_ids"]
    assert len(ids) == 6 and len(training) == 3
    folder = root / "language_probe" / model.name / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    control = json.loads(
        (root / "eval/matched" / model.name / f"{task}-{seed}.json").read_text()
    )
    assert control["weights"] == ep["weights"]
    original = prompts.index(" ".join(control["instruction"].split()))
    if args.model:
        if not args.out:
            p.error("An alternate policy requires its own --out")
        model = args.model.resolve()
        info = json.loads((model / "policy.json").read_text())
        if info.get("adaptation", {}).get("base_digest") != ep["weights"]:
            raise ValueError("Unexpected base for comparison")
        folder = args.out.resolve() / str(seed)
        folder.mkdir(parents=True, exist_ok=True)
    # Counterbalance the order across the three original scene seeds.
    shift = (seed // 100) % len(ids)
    order = ids[shift:] + ids[:shift]

    def takeover(env, reference, reset, positive, missed, base):
        assert reference == control["reference"] and reference["eligible"]
        for token in order:
            for key, snapshot in (("normal", positive), ("miss", missed)):
                stem = folder / f"{token:02}-{key}"
                if stem.with_suffix(".json").is_file():
                    raise FileExistsError(stem)
                _, _, measured = reset(snapshot)
                assert measured == reference[key]
                row, cmd, frames = run(
                    env,
                    request,
                    prompts[token],
                    info["weights_sha256"],
                    budget=reference["budget"],
                )
                row.update(
                    seed=seed,
                    branch=key,
                    epoch=info["epoch"],
                    prompt_id=token,
                    source="recovery" if token in training else "release",
                    original=(token == original),
                    initial=measured,
                    first_gripper_commands=cmd[0, 6::7].tolist(),
                    terminal_dz=float((heights(env) - base).max()),
                )
                np.save(stem.with_suffix(".npy"), cmd)
                video(stem.with_suffix(".mp4"), frames, 6.25)
                save(stem.with_suffix(".json"), row)
                print(
                    seed,
                    token,
                    key,
                    row["success"],
                    row["steps"],
                    row["first_gripper_commands"],
                    flush=True,
                )

    init()
    with worker(model) as request:
        probe(pilot, task, seed, True, takeover=takeover)


if __name__ == "__main__":
    main()
