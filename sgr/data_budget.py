"""How many additional failure/recovery groups are needed for the frozen readout?"""

import csv
from pathlib import Path

import numpy as np
import torch

from .refit import load
from .report import write
from .train import fit


def main():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    data, x = load(Path("cache/features.npz"))
    sim = data.source == "sim"
    added = sim & (data.ids >= 336)
    base = ~data.validation & ~added
    val = sim & data.validation
    groups = np.unique(data.group[added & ~data.validation])
    assert len(groups) == 76 and base.sum() == 352
    rng = np.random.default_rng(2312)
    runs = []
    budgets = [0, 4, 8, 16, 32, 64, len(groups)]
    for repeat in range(10):
        order = rng.permutation(groups)
        for n in budgets:
            if n in (0, len(groups)) and repeat:
                continue
            train = base | (added & np.isin(data.group, order[:n]))
            assert not (train & data.validation).any() and train.sum() == base.sum() + n * 4
            net = fit(x, data, train, 300)
            with torch.inference_mode():
                pred = net(x).sigmoid().numpy()
            selected = pred[np.arange(len(x)), data.action]
            ok = (selected >= 0.5) == data.label
            row = dict(
                repeat=repeat,
                extra_groups=n,
                extra_trials=4 * n,
                all=int(ok[val].sum()),
                original=int(ok[val & ~added].sum()),
                additional=int(ok[val & added].sum()),
                carry=int(ok[val & (data.action == 0)].sum()),
                retry=int(ok[val & (data.action == 1)].sum()),
                brier=float(np.square(selected[val] - data.label[val]).mean()),
            )
            runs.append(row)
            if n == len(groups):
                with np.load("checkpoints/coin/predictions.npz") as d:
                    np.testing.assert_allclose(pred, d["pred"], rtol=1e-5, atol=1e-5)
    summary = dict(
        seed=2312,
        validation=dict(
            all=int(val.sum()), original=int((val & ~added).sum()), additional=int((val & added).sum())
        ),
        quantiles=[0, 50, 100],
        by_extra_train_groups={},
    )
    for n in budgets:
        records = [r for r in runs if r["extra_groups"] == n]
        summary["by_extra_train_groups"][str(n)] = {
            k: np.percentile([r[k] for r in records], [0, 50, 100]).tolist()
            for k in ["all", "original", "additional", "carry", "retry", "brier"]
        }
        print(n, len(records), summary["by_extra_train_groups"][str(n)]["all"], flush=True)
    write(Path("results/data_budget.json"), summary)
    with Path("results/data_budget.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(runs[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(runs)


if __name__ == "__main__":
    main()
