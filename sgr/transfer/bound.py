"""Export an inference variant that re-verifies once the supervised tracking window expires."""

import argparse
import json
from pathlib import Path
from ..robotwin.scene import save


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    best = json.loads((a.source / "best.json").read_text())
    epoch = best["path"]
    meta = json.loads((a.source / epoch / "policy.json").read_text())
    window = meta["adaptation"]["continuation"]
    if not window or window % meta["config"]["period"]:
        raise ValueError("Invalid continuation")
    dst = a.dest / epoch
    dst.mkdir(exist_ok=False, parents=True)
    (dst / "policy.safetensors").hardlink_to(a.source / epoch / "policy.safetensors")
    save(dst / "policy.json", dict(meta, recovery_horizon=window))
    save(a.dest / "best.json", dict(best, trained=a.source.name))


if __name__ == "__main__":
    main()
