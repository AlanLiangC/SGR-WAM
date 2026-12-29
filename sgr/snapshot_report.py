"""Verify the physical readbacks and initial observations saved by the live process."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .observations import CAMERAS
from .simulation.snapshot import assert_identical, digest
from .train import save


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def fingerprint(fields):
    h = hashlib.sha256()
    for name, x in sorted(fields.items()):
        h.update(json.dumps((name, x.shape, str(x.dtype))).encode())
        h.update(x.tobytes())
    return h.hexdigest()


def verify_initial(initial, branch, use_snapshot):
    physical = {k: v for k, v in initial.items() if k != "rgb"}
    assert_identical(
        physical, {k: v for k, v in branch.items() if k not in {"rgb", "fresh"}}
    )
    source = initial["rgb"] if use_snapshot else branch["fresh"]
    np.testing.assert_array_equal(branch["rgb"], source, strict=True)
    state_hash = fingerprint(physical)
    if state_hash != fingerprint({k: branch[k] for k in physical}):
        raise ValueError("Initial state is numerically equal but differs in bytes")
    return dict(
        physical_fields=len(physical) - 1,
        physical_and_q_sha256=state_hash,
        exact_rgb=np.array_equal(initial["rgb"], branch["rgb"]),
        observation_sha256=fingerprint({k: branch[k] for k in ("rgb", "q")}),
        fresh_rgb_mae=float(
            np.abs(branch["fresh"].astype(float) - initial["rgb"]).mean()
        ),
    )


def control_check(source, control, reset):
    """Compare a repeated four-step expert prefix, separate from all policy runs."""
    np.testing.assert_array_equal(control["action"], source["action"][:4])
    for k in ("q", "rgb"):
        np.testing.assert_array_equal(control[k][0], reset[k])
        if control[k].shape != source[k][:5].shape:
            raise ValueError("Control must include the observation after step four")
    delta = np.abs(control["q"] - source["q"][:5])
    if not np.array_equal(control["q"], source["q"][:5]):
        raise ValueError("Repeated expert commands produced different joint states")
    render = np.abs(control["rgb"].astype(float) - source["rgb"][:5])
    return dict(
        steps=4,
        q_exact=np.array_equal(control["q"], source["q"][:5]),
        joint_max=float(delta.max()),
        rgb_mae_by_step=render.mean((1, 2, 3, 4)).tolist(),
    )


def collect(root, scene):
    folder = root / scene["tag"] / scene["task"]
    model = root / "models" / scene["tag"]
    record = folder / f"s{scene['seed']}_l{scene['layout']:03}_snapshot_d0.json"
    result = json.loads(record.read_text())
    expert = json.loads((folder / "expert.json").read_text())
    check = json.loads((model / "check.json").read_text())
    manifest = json.loads((model / "policy.json").read_text())
    initial = load(folder / "initial.npz")
    source = load(folder / "expert.npz")
    predicted = load(model / "after.npz")
    trace_hash = hashlib.sha256((folder / "expert.npz").read_bytes()).hexdigest()
    if (
        not expert["success"]
        or (result["task"], result["seed"], result["layout"])
        != (scene["task"], scene["seed"], scene["layout"])
        or result["source_demo"] != f"episode_{scene['demo']:07}"
        or result["source_demo"] != expert["source_demo"]
        or result["instruction"] != expert["instruction"]
        or result["steps"] != manifest["step"]
        or manifest["fit_demo"] != [scene["task"], expert["source_demo"]]
        or manifest["training"] != dict(trace=True, tail=True, windows=expert["steps"])
        or result["checkpoint"] != manifest["weights_sha256"]
        or result["checkpoint"] != check["checkpoint"]
        or result["checkpoint"]
        != hashlib.sha256((model / "policy.safetensors").read_bytes()).hexdigest()
        or result["trace_sha256"] != trace_hash
        or check["trace_sha256"] != trace_hash
        or expert["rgb_sha256"] != digest(source["rgb"][0])
        or expert["q_sha256"] != digest(source["q"][0])
    ):
        raise ValueError(f"Mismatched training trace in {folder}")
    np.testing.assert_array_equal(source["q"], predicted["q"])
    np.testing.assert_array_equal(source["action"], predicted["target"])
    np.testing.assert_array_equal(initial["rgb"], source["rgb"][0])
    np.testing.assert_array_equal(initial["q"], source["q"][0])
    if any(len(source[k]) != expert["steps"] for k in ("q", "rgb", "action")):
        raise ValueError("Incomplete training trace")
    if any(f"{c}/{k}" not in initial for c in CAMERAS for k in ("K", "T")):
        raise ValueError("Missing camera calibration")
    preflight = load(folder / "preflight_initial.npz")
    verify_initial(initial, preflight, False)
    result.update(
        control=control_check(source, load(folder / "control.npz"), preflight),
        expert_steps=expert["steps"],
        training_windows=len(source["q"]),
        initial_observation_sha256=fingerprint({k: initial[k] for k in ("rgb", "q")}),
        min_train_live_pct=min(m["live_pct"] for m in check["memory"]),
    )
    first_commands = {}
    for name in ("snapshot", "fresh", "playback"):
        row = result["cases"][name]
        reset = load(folder / f"{name}_initial.npz")
        row["verified"] = verify_initial(initial, reset, name == "snapshot")
        if (
            row["initial"]["rgb_sha256"] != digest(reset["rgb"])
            or row["initial"]["q_sha256"] != digest(reset["q"])
            or row["initial"]["rerender_sha256"] != digest(reset["fresh"])
        ):
            raise ValueError("Initial measurements differ from episode record")
        trace = load(folder / f"{name}.npz")
        cmd = trace["action"]
        if len(cmd) != row["steps"] or not np.isfinite(cmd).all():
            raise ValueError("Incomplete simulation")
        if name == "playback":
            a = predicted["action"]
            np.testing.assert_array_equal(
                cmd, a[np.minimum(np.arange(len(cmd)), len(a) - 1)]
            )
            continue
        if (
            row["decisions"] != len(trace["q"])
            or row["decisions"] != len(trace["rgb"])
            or row["decisions"] != (len(cmd) + 3) // 4
        ):
            raise ValueError("Unexpected feedback interval")
        for key in ("rgb", "q"):
            np.testing.assert_array_equal(reset[key], trace[key][0], strict=True)
        first_commands[name] = cmd[:4]
        row["first_block_max_vs_teacher_input"] = float(
            np.abs(cmd[:4] - predicted["action"][:4]).max()
        )
        row["first_block_max_vs_expert"] = float(
            np.abs(cmd[:4] - source["action"][:4]).max()
        )
        row["first_block_arm_max_rad"] = float(
            np.abs(cmd[:4] - source["action"][:4]).reshape(-1, 7)[:, :6].max()
        )
        first = check["episode"]["events"][0][0]
        if first < min(len(cmd), len(source["action"])):
            row["demo_contact_step"] = first
            row["arm_max_rad_at_demo_contact"] = float(
                np.abs(cmd[first] - source["action"][first]).reshape(2, 7)[:, :6].max()
            )
            row["teacher_input_arm_max_rad_at_demo_contact"] = float(
                np.abs(predicted["action"][first] - source["action"][first])
                .reshape(2, 7)[:, :6]
                .max()
            )
    result["rerender_first_block_arm_max_rad"] = float(
        np.abs(first_commands["fresh"] - first_commands["snapshot"])
        .reshape(-1, 7)[:, :6]
        .max()
    )
    return result


def report(root, tags=("p92", "p0", "s0")):
    index = {
        s["tag"]: s for s in json.loads(Path("configs/fit_scenes.json").read_text())
    }
    scenes = [collect(root, index[tag]) for tag in dict.fromkeys(tags)]
    totals = {
        name: sum(s["cases"][name]["success"] for s in scenes)
        for name in ("snapshot", "fresh", "playback")
    }
    return dict(episodes_per_case=len(scenes), success=totals, scenes=scenes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tags", nargs="+", default=["p92", "p0", "s0"])
    args = p.parse_args()
    data = report(args.root, args.tags)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, data)
    print(data["success"])


if __name__ == "__main__":
    main()
