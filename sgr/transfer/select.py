"""Choose the deployment checkpoint solely on matched development interventions."""

import argparse
import hashlib
import json
from pathlib import Path

from ..robotwin.scene import save

CANDIDATES = ("base", "early", "multi", "reach", "follow", "bounded", "wider")


def read(path):
    return json.loads(path.read_text())


def verify(record, control):
    for key in (
        "task",
        "seed",
        "branch",
        "instruction",
        "prefix",
        "initial",
        "limit",
        "control",
        "teacher",
    ):
        if record[key] != control[key]:
            raise ValueError(f"Changed development control: {key}")
    if not record["teacher"]:
        raise ValueError("Expected a verified recoverable fork")


def summary(rows):
    missed = [r for r in rows if r["branch"] == "miss"]
    normal = [r for r in rows if r["branch"] == "normal"]
    return dict(
        pairs=len(missed),
        normal=sum(r["success"] for r in normal),
        miss=sum(r["success"] for r in missed),
        interrupted=sum(r["interventions"] > 0 for r in normal),
        detected=sum(r["events"][0].get("retry", False) for r in missed),
        longest=max(sum(e.get("retry", False) for e in r["events"]) for r in missed),
        exhausted=sum(
            r["interventions"] == len(r["events"]) and not r["success"] for r in missed
        ),
        steps=sum(r["steps"] for r in missed),
    )


def ranking(s):
    return (
        s["normal"],
        -s["interrupted"],
        s["miss"],
        -s["exhausted"],
        s["detected"],
        -s["steps"],
    )


def choose(root):
    scores = {}
    reference = {p.name: read(p) for p in (root / "eval/base/dev").glob("*.json")}
    if len(reference) != 16:
        raise ValueError("Incomplete controls")
    for name in CANDIDATES:
        model = root / name if name != "base" else root.parent / "rt50"
        folder = model / read(model / "best.json")["path"]
        meta = read(folder / "policy.json")
        rows = []
        for filename, base in reference.items():
            r = read(root / "eval" / name / "dev" / filename)
            verify(r, base)
            if r["weights"] != meta["weights_sha256"]:
                raise ValueError("Wrong weights")
            rows.append(r)
        scores[name] = summary(rows)
    winner = max(CANDIDATES, key=lambda key: ranking(scores[key]))
    if winner == "base":
        raise ValueError("No deployment improvement")
    path = Path(winner) / read(root / winner / "best.json")["path"]
    meta = read(root / path / "policy.json")
    return dict(
        name=winner,
        path=str(path),
        weights=meta["weights_sha256"],
        base=meta["adaptation"]["base_digest"],
        manifest=hashlib.sha256((root / path / "policy.json").read_bytes()).hexdigest(),
        scores=scores,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/transfer"))
    a = p.parse_args()
    decision = choose(a.root)
    print(json.dumps(decision, indent=2))
    dest = a.root / "selected.json"
    if dest.exists() and read(dest) != decision:
        raise ValueError("Selection already frozen")
    save(dest, decision)
