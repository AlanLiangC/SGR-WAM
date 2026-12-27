"""Re-score the exact archived wrists independently of the simulator and controller."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .report import write
from .train import scores
from .world import OutcomeModel


def inputs(folder):
    for file in sorted(folder.glob("s*_*.json")):
        d = json.loads(file.read_text())
        with np.load(file.with_suffix(".npz")) as archive:
            transfer = d["policy"] == "fastwam"
            events = ([d["check"], *d["followup"]] if d["check"] else []) if transfer else d["decisions"]
            for attempt, event in enumerate(events):
                hand = int(event["hand"] == "right")
                name = f"wrist{attempt}"
                if transfer:
                    name = "first0" if attempt == 0 else f"w_{event['step']}_{hand}"
                coin = archive["coin"]
                dz = coin[event["step"], 2] - coin[0, 2]
                yield dict(
                    case=file.stem,
                    policy=d.get("mode", d["policy"]),
                    fault=d.get("fault", "natural"),
                    attempt=attempt,
                    rgb=archive[name] if name in archive else None,
                    held=bool(dz >= 0.012),
                    carry=event["carry"],
                    retry=event.get("retry"),
                    decision=event["decision"],
                )


@torch.inference_mode()
def investigate(source):
    torch.set_num_threads(2)
    records = list(inputs(source))
    missing = [r["case"] for r in records if r["rgb"] is None]
    if any(r["attempt"] == 0 or r["fault"] != "natural" for r in records if r["rgb"] is None):
        raise ValueError("Missing saved wrist observation")
    rows = [r for r in records if r["rgb"] is not None]
    frames = torch.from_numpy(np.stack([r["rgb"] for r in rows]))
    expected = np.array([[r["carry"], r["retry"] if r["retry"] is not None else np.nan] for r in rows])

    def predict(directory):
        net = OutcomeModel.load(directory)
        return torch.cat([net(f) for f in frames.split(32)]).sigmoid().numpy()

    yh = predict("checkpoints/coin")
    original = predict("checkpoints/delay")
    valid = np.isfinite(expected)
    np.testing.assert_allclose(yh[valid], expected[valid], rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(yh[valid] >= 0.5, expected[valid] >= 0.5)
    report = dict(
        events=len(records),
        replayed=len(rows),
        missing_recheck=missing,
        max_abs_score_delta=float(np.nanmax(abs(yh - expected))),
        groups={},
    )

    def col(key):
        return np.array([r[key] for r in rows])

    for fault in sorted(set(col("fault"))):
        groups = report["groups"][fault] = {}
        for name in sorted(set(col("policy"))):
            for attempt in (0, 1):
                mask = (col("fault") == fault) & (col("policy") == name) & (col("attempt") == attempt)
                if not mask.any():
                    continue
                groups[f"{name}_{1 + attempt}"] = dict(
                    carry_vs_short_lift=scores(yh[:, 0], col("held"), mask),
                    without_reopening_data=scores(original[:, 0], col("held"), mask),
                    low_both=int((mask & valid[:, 1] & (yh[:, 0] < 0.5) & (yh[:, 1] < 0.5)).sum()),
                    empty_allowed=int((mask & ~col("held") & (col("decision") == "carry")).sum()),
                )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=["main", "ablation", "transfer", "refresh"])
    args = p.parse_args()
    source = Path("runs") / args.name
    out = Path("results") / args.name
    if not (out / "metrics.json").is_file():
        p.error("Run the corresponding report first")
    data = investigate(source)
    write(out / "signals.json", data)
    print("verified", data["replayed"], "/", data["events"], "events", data["max_abs_score_delta"])
