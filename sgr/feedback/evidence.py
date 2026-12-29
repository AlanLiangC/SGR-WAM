"""Checks and descriptive diagnostics that never feed into model selection."""

import numpy as np

from .contact import PULSE, RELEASE


def check_intervention(row, actions, recorded):
    """Cross-check the applied controls against the original requests and fault timing."""
    branch = row["branch"]
    n = len(actions)
    if (
        recorded["q"].shape != ((n + 7) // 8, 14)
        or recorded["dz"].ndim != 2
        or len(recorded["dz"]) != n
        or any(not np.isfinite(recorded[k]).all() for k in ("q", "dz"))
    ):
        raise ValueError("Invalid observations or physical measurements")
    if (branch == "delay") != ("requested" in recorded):
        raise ValueError("Missing or unexpected pre-fault commands")
    requested = recorded["requested"] if branch == "delay" else actions
    if requested.shape != actions.shape or not np.isfinite(requested).all():
        raise ValueError("Invalid pre-fault commands")
    triggers = np.flatnonzero(requested[:, 6::7].min(1) < RELEASE)
    expected = actions if branch != "delay" else requested.copy()
    for key, length in (("pulse", PULSE), ("delay", 24)):
        interval = None
        if key == branch:
            interval = [None, None]
            if triggers.size:
                start = int(triggers[0])
                stop = min(start + length, n)
                interval = [start, stop]
                if key == "delay":
                    grip = expected[start:stop, 6::7]
                    grip[grip < RELEASE] = 1.0
        if row.get(key) != interval:
            raise ValueError(f"Unexpected {key} interval")
    if not np.array_equal(actions, expected):
        raise ValueError("Applied commands disagree with the actuator fault")
    return requested


def check_events(row):
    """A retry must discard the previous plan and run three blocks unless the episode ends."""
    phase = None
    for event in row["events"]:
        if not np.isfinite(event["latency_ms"]) or event["latency_ms"] < 0:
            raise ValueError("Invalid policy time")
        if event.get("verified"):
            values = np.array([event[k] for k in ("retry_p", "gate", "forecast")])
            if not np.all((values >= 0) & (values <= 1)):
                raise ValueError("Invalid feedback probabilities")
        if event.get("buffer_reset"):
            if phase is not None or not event.get("verified"):
                raise ValueError("Invalid buffer reset")
            phase = 0
        if (
            bool(event["retry"]) != (phase is not None)
            or event.get("recovery_block") != phase
        ):
            raise ValueError("Unexpected recovery action")
        if phase is not None:
            if event["hand_back"] != (phase == 2):
                raise ValueError("Invalid policy handoff")
            phase = None if phase == 2 else phase + 1
    if row["interventions"] != sum(e["retry"] for e in row["events"]):
        raise ValueError("Wrong number of recovery blocks")


def timing(events):
    """Measure synchronous policy calls, not video decoding or simulator throughput."""

    def summary(selected):
        a = [e["latency_ms"] for e in selected]
        if not a:
            return {"n": 0}
        return {
            "n": len(a),
            "mean_ms": round(float(np.mean(a)), 3),
            "p50_ms": round(float(np.median(a)), 3),
            "p95_ms": round(float(np.quantile(a, 0.95)), 3),
        }

    active = [e for e in events if e["step"]]
    return {
        "warm": summary(active),
        "proposal": summary(e for e in active if e["proposed"]),
        "verify_only": summary(
            e
            for e in active
            if not e["proposed"] and e.get("verified") and not e["retry"]
        ),
        "retry": summary(e for e in active if e["retry"]),
        "queue_only": summary(
            e
            for e in active
            if not e["proposed"] and not e.get("verified") and not e["retry"]
        ),
        "euler_per_query": round(
            sum(e["euler_steps"] for e in active) / max(1, len(active)), 3
        ),
    }


def intervention_summary(rows):
    """Separate improvements from changes to the nominal policy or early intervention."""
    triggered = [r for r in rows if r["b"]["resets"]]
    repeat = [r for r in triggered if len(r["b"]["resets"]) > 1]
    reacted = [
        r
        for r in triggered
        if r["b"]["fault"][0] is not None and r["b"]["resets"][0] >= r["b"]["fault"][0]
    ]
    restored = [r for r in reacted if r["b"]["resets"][0] >= r["b"]["fault"][1]]
    gained = [r for r in rows if r["b"]["success"] and not r["a"]["success"]]
    latency = [r["b"]["resets"][0] - r["b"]["fault"][1] for r in reacted]

    def solved(group):
        return {"n": len(group), "success": sum(r["b"]["success"] for r in group)}

    return {
        "triggered": solved(triggered),
        "repeated": solved(repeat),
        "after_fault_start": solved(reacted),
        "after_fault_stop": solved(restored),
        "max_resets": max((len(r["b"]["resets"]) for r in triggered), default=0),
        "wins_equal_prefix_reset": sum(
            bool(r["b"]["resets"]) and r["prefix_equal"] for r in gained
        ),
        "median_reset_minus_fault_stop": float(np.median(latency)) if latency else None,
    }


def disrupted(rows, normals):
    """Count rescues within the control's own normal successes that the fault broke."""
    lookup = {(r["task"], r["start"]): r for r in normals}
    baseline = [
        r
        for r in rows
        if (r["task"], r["start"]) in lookup
        and lookup[r["task"], r["start"]]["a"]["success"]
    ]
    failures = [
        r for r in baseline if not r["a"]["success"] and r["a"]["fault"][0] is not None
    ]
    rescues = [r for r in failures if r["b"]["success"]]
    return {
        "normal_success": len(baseline),
        "failed_with_fault": len(failures),
        "rescued": len(rescues),
        "rescued_with_equal_prefix_reset": sum(
            bool(r["b"]["resets"]) and r["prefix_equal"] for r in rescues
        ),
    }
