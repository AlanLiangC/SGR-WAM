"""Publish lossless local input pairs with the unrounded recorded model outputs."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from .motor import wrist
from .report import DOJO, ROOT, write
from .sensitivity import VARIANTS, choose_pairs, observations


def prepare(dest, data):
    dest.mkdir(exist_ok=True, parents=True)
    summary = json.loads((ROOT / "results/sensitivity/metrics.json").read_text())
    rows = []
    for meta, pos, neg in choose_pairs():
        prefix = f"episode_{meta['episode']:03d}"
        obs = observations(data, meta, pos, neg)
        with np.load(ROOT / f"runs/sensitivity/{prefix}.npz") as d:
            assert json.loads(str(d["metadata"])) == meta
            commands = d["actions"][:, :, meta["hand"]]
            scores = d["scores"]
        record = dict(meta, variants={})
        for i in (0, 3, 4, 5, 6):
            frame = wrist(obs[i], meta["hand"])[64:192, 64:192]
            name = f"{prefix}_{VARIANTS[i]}.png"
            Image.fromarray(frame).save(dest / name)
            record["variants"][VARIANTS[i]] = dict(
                file=name, carry=float(scores[i]), grip=commands[i, :, -1].tolist()
            )
        for width, n in [(128, 3), (40, 5)]:
            # Compare a full action chunk for one hand. Each time point is an
            # RMS over its six arm joints, excluding the gripper.
            delta = commands[n, :, :-1].astype(float) - commands[n + 1, :, :-1].astype(float)
            record["rms" + str(width)] = np.sqrt(np.mean(delta**2, axis=1)).tolist()
        rows.append(record)
    assert len(rows) == summary["n"] == 20
    values = dict(summary=summary, cases=rows)
    write(dest / "cues.json", values, False)
    template = ROOT / "sgr/cues.html"
    font = DOJO / ".runtime/noto.ttf"
    if font.is_file() and shutil.which("pyftsubset"):
        subprocess.run(
            ["pyftsubset", str(font), f"--text-file={template}", f"--output-file={dest}/cue.ttf"],
            check=True,
        )
    else:
        shutil.copyfile(DOJO / "web/static/han.ttf", dest / "cue.ttf")
    shutil.copyfile(DOJO / "web/static/OFL.txt", dest / "OFL.txt")
    raw = json.dumps(values, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    tmp = dest / "cues.tmp"
    tmp.write_text(template.read_text().replace("/*CUES*/null", raw))
    tmp.replace(dest / "cues.html")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--review", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path(os.environ["SGR_DATA"]))
    args = p.parse_args()
    prepare(args.review, args.data)
