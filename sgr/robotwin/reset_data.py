"""Validate paired interventions before sampling semantic or corrective targets."""

import json

import numpy as np


def load_case(folder, name, row, text, confirmed_miss, *, lengths=False):
    with np.load(folder / f"{name}.npz", allow_pickle=False) as z:
        rgb, q, a, dz, t = (z[k] for k in ("rgb", "q", "action", "dz", "times"))
    if (
        not len(a)
        or len(a) != row["steps"]
        or not np.array_equal(t, np.r_[np.arange(0, len(a), 4), len(a)])
        or not (len(rgb) == len(q) == len(dz) == len(t))
        or not all(np.isfinite(x).all() for x in (q, a, dz))
        or float(dz[-1].max()) != row["terminal_dz"]
    ):
        raise ValueError("Invalid RoboTwin reset trace")
    success = bool(
        row["success"]
        and name.endswith("_retry")
        and dz[0].max() < 0.01
        and dz[-1].max() >= 0.03
    )
    if row["teacher"] != success:
        raise ValueError("Inconsistent successful retry flag")
    teacher = success and confirmed_miss
    # Observe the actual outcome even when the perturbation failed to cause a miss.
    phase = 1 + (dz.max(1) >= 0.02).astype(int)
    nxt = np.minimum(np.arange(len(t)) + 1, len(t) - 1)
    targets = a[np.minimum(t[:, None] + np.arange(24), len(a) - 1)]
    info = np.column_stack(
        [
            np.full(len(t), text),
            phase,
            phase[nxt],
            (t < len(a)) & teacher,
            np.ones(len(t)),
        ]
    )
    if lengths:
        info = np.column_stack((info, np.minimum(len(a) - t, 24)))
    return rgb, q, targets, info, teacher


def resets(directory, meta, split, *, lengths=False):
    episodes = {
        (e["task"], e["id"]): e for e in meta["episodes"] if e["split"] == split
    }
    pairs = sorted((directory / split).glob("*/*/reset.json"))
    if not pairs:
        raise ValueError(f"No measured resets for {split}")
    for path in pairs:
        root = path.parent
        item = json.loads(path.read_text())
        task, seed = root.parent.name, int(root.name)
        ident = f"episode_{seed:07}"
        ep = episodes[task, ident]
        cases = item["cases"]
        if (
            item["source"] != ep["trace_sha256"]
            or set(cases)
            != {"normal_continue", "miss_continue", "miss_retry", "open_retry"}
            or cases["miss_continue"]["initial_sha256"]
            != cases["miss_retry"]["initial_sha256"]
        ):
            raise ValueError(f"Unpaired reset branches at {root}")
        failed = cases["miss_continue"]
        confirmed = not failed["success"] and failed["terminal_dz"] < 0.01
        for name, row in cases.items():
            rgb, q, a, info, teacher = load_case(
                root, name, row, ep["text"], confirmed, lengths=lengths
            )
            yield (
                dict(task=task, source_demo=ident, variant=name, teacher=teacher),
                rgb,
                q,
                a,
                info,
            )


def contacts(directory, meta, *, lengths=False):
    """Reuse only verified training pairs. The first commands of each pair share identical q."""
    from hashlib import sha256

    sources = {
        (e["task"], e["id"]): e
        for e in meta["episodes"]
        if e["split"] == "train" and e.get("backend") == "robotwin"
    }
    for path in sorted((directory / "train").glob("*/*/contact/*/pair.json")):
        folder = path.parent
        root = folder.parents[1]
        task = root.parent.name
        ep = sources[task, f"episode_{int(root.name):07}"]
        pair = json.loads(path.read_text())
        cut = pair["cut"]
        cases = pair["cases"]
        miss = cases["miss_continue"]
        if (
            pair["source"] != ep["trace_sha256"]
            or int(folder.name) != cut
            or sha256(np.load(root / "plan.npy")[:cut].tobytes()).hexdigest()
            != pair["prefix_sha256"]
            or miss["initial_sha256"] != cases["miss_retry"]["initial_sha256"]
        ):
            raise ValueError("Changed source or unpaired missed grasp")
        confirmed = not miss["success"] and miss["terminal_dz"] < 0.01
        failed, retry = [
            load_case(folder, k, cases[k], ep["text"], confirmed, lengths=lengths)
            for k in ("miss_continue", "miss_retry")
        ]
        if not retry[-1] or failed[3][0, 1] != 1:
            continue
        # Resetting during a loaded contact can lose solver state. Use the
        # uninterrupted, successful native demonstration as the positive.
        trace = root / "expert.npz"
        if sha256(trace.read_bytes()).hexdigest() != ep["trace_sha256"]:
            raise ValueError("Changed successful control")
        with np.load(trace) as z:
            a = z["action"]
            if (
                sha256(a[:cut].tobytes()).hexdigest() != pair["prefix_sha256"]
                or z["dz"][cut].max() < 0.02
            ):
                raise ValueError("No matching successful lift")
            idx = np.arange(cut, len(a), 4)
            rgb, q = z["rgb"][idx], z["q"][idx]
            phases = 1 + (z["dz"][idx].max(1) >= 0.02).astype(int)
        for side in (failed, retry):
            np.testing.assert_array_equal(q[0], side[1][0], strict=True)
        actions = a[np.minimum(idx[:, None] + np.arange(24), len(a) - 1)]
        ones = np.ones(len(idx))
        info = np.column_stack(
            [ones * ep["text"], phases, np.r_[phases[1:], phases[-1]], ones, ones]
        )
        if lengths:
            info = np.column_stack((info, np.minimum(len(a) - idx, 24)))
        yield task, (rgb, q, actions, info), failed[:4], retry[:4]
