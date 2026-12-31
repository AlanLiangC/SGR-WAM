"""Paired outcomes and confidence intervals for the final SGR-WAM evaluation."""

import math
from collections import Counter

import numpy as np


def clustered(rows, left, right):
    """Keep repeat episodes of the same task and identical starts together."""
    groups = []
    for row in rows:
        task, image = row["task"], row["rgb"]
        cluster = [row]
        for i in range(len(groups) - 1, -1, -1):
            if any(x["task"] == task or x["rgb"] == image for x in groups[i]):
                cluster.extend(groups.pop(i))
        groups.append(cluster)
    counts = np.array(
        [
            [sum(int(r[right]) - int(r[left]) for r in group), len(group)]
            for group in groups
        ]
    )
    rng = np.random.default_rng(48219)
    draws = counts[rng.integers(len(groups), size=(20000, len(groups)))].sum(1)
    lo, hi = np.quantile(100 * draws[:, 0] / draws[:, 1], [0.025, 0.975])
    # Exact randomization distribution by integer convolution. One sign per
    # task group instead of treating the two starts as independent tasks.
    mass = Counter({0: 1})
    for d in counts[:, 0].tolist():
        updated = Counter()
        for v, n in mass.items():
            updated[v + d] += n
            updated[v - d] += n
        mass = updated
    threshold = abs(counts[:, 0].sum())
    p = sum(n for v, n in mass.items() if abs(v) >= threshold) / sum(mass.values())
    return {
        "clusters": len(groups),
        "unique_starts": len({r["rgb"] for r in rows}),
        "cluster_interval_pp": [round(float(lo), 2), round(float(hi), 2)],
        "cluster_sign_p": p,
    }


def compare(rows, left, right):
    if not rows:
        raise ValueError("Empty comparison")
    win = sum(r[right] and not r[left] for r in rows)
    lose = sum(r[left] and not r[right] for r in rows)
    discordant = win + lose
    prob = min(
        1.0,
        2
        * sum(math.comb(discordant, i) for i in range(min(win, lose) + 1))
        / 2**discordant,
    )
    return {
        "n": len(rows),
        "base": sum(x[left] for x in rows),
        "success": sum(x[right] for x in rows),
        "gains": win,
        "losses": lose,
        "delta_pp": round(100 * (win - lose) / len(rows), 3),
        "sign_p": prob,
        **(clustered(rows, left, right) if "rgb" in rows[0] else {}),
    }


def unique_first_frames(rows):
    """Sensitivity analysis fixed before testing. Use the first task in panel order."""
    by_rgb = {}
    for row in rows:
        by_rgb.setdefault(row["rgb"], row)
    return list(by_rgb.values())


def gate_statistics(rows, mode, floor):
    peak = np.asarray([r[mode + "_peak_risk"] for r in rows])
    means = np.asarray([r[mode + "_mean_risk"] for r in rows])
    success = np.asarray([r[mode] for r in rows], dtype=bool)
    return {
        "n": len(rows),
        "peak_median": float(np.median(peak)),
        "peak_p95": float(np.quantile(peak, 0.95)),
        "mean_episode_gate": float(floor + (1 - floor) * means.mean()),
        "risk_ge_half": int((peak >= 0.5).sum()),
        "risk_ge_half_and_success": int(((peak >= 0.5) & success).sum()),
        "risk_ge_half_and_failure": int(((peak >= 0.5) & ~success).sum()),
    }
