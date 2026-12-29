"""Paired contact intervention, with no demonstration actions after policy takeover."""

import argparse
import json
from pathlib import Path

import numpy as np

from .policy_client import worker
from .recovery import closing, execute, slip
from .scene import heights, measure_reset, physical, restore, save, sha, state
from .simulator import init, observe, setup


def probe(run, task, seed, matched, contact=False, *, takeover=None):
    folder = run / "scenes/test" / task / str(seed)
    src = json.loads((folder / "expert.json").read_text())
    out = folder / "matched" if matched else folder
    out.mkdir(exist_ok=True)
    path = out / "probe.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    labels = ("contact",) if contact else ("joint", "observed")
    if (contact or takeover) and not previous:
        raise ValueError("Run the reference intervention before scoring contact")
    if takeover is None and any(k in previous for k in labels):
        raise FileExistsError(path)
    with np.load(folder / "initial.npz") as z:
        initial = {k: z[k] for k in src["initial"]}
    with np.load(folder / "expert.npz") as z:
        lift = int(np.flatnonzero(z["dz"].max(1) >= (0.04 if matched else 0.02))[0])
    plan = np.load(folder / "plan.npy")
    begin, _, cols = closing(plan)
    start = initial["physics"].tobytes(), initial["q"]
    env = setup(task, seed)
    result = dict(task=task, seed=seed, cut=lift, budget=80)
    try:
        env.set_instruction(instruction=src["instruction"])
        measure_reset(env, start, initial)
        base = heights(env)
        execute(env, plan[:begin])
        anchor = state(env)
        execute(env, plan[begin:lift])
        positive = state(env)
        restore(env, anchor)
        opened = plan.copy()
        opened[begin:lift, cols] = plan[begin - 1, cols]
        if matched:
            slip(env, plan[begin:lift])
        else:
            execute(env, opened[begin:lift])
        missed = state(env)
        if matched:
            np.testing.assert_array_equal(positive[1], missed[1])
            if np.any(missed[1][cols] > 0.05):
                raise ValueError("Expected closed grippers on both branches")
            result["prefix_sha256"] = sha(plan[:lift].tobytes())

        def reset(snap):
            restore(env, snap)
            rgb, q = observe(env)
            observed = physical(env)
            return (
                rgb,
                q,
                dict(
                    state=sha(observed["physics"].tobytes()),
                    rgb=sha(rgb.tobytes()),
                    dz=float((heights(env) - base).max()),
                ),
            )

        def reference(seq):
            reset(missed)
            for cmd in seq:
                env.take_action(cmd, action_type="qpos")
                if env.eval_success:
                    break
            return bool(env.eval_success)

        result["continue_success"] = reference(plan[lift:])
        result["retry_success"] = reference(
            np.concatenate([opened[lift - 2 : begin - 1 : -1], plan[begin:]])
        )
        for which, snapshot in (("normal", positive), ("miss", missed)):
            rgb, q, result[which] = reset(snapshot)
            if matched and not previous:
                np.savez(out / f"{which}.npz", rgb=rgb, q=q)
        result["eligible"] = bool(
            result["normal"]["dz"] >= 0.02
            and result["miss"]["dz"] < 0.01
            and not result["continue_success"]
            and result["retry_success"]
        )
        print("Controls", result, flush=True)
        if previous:
            if any(previous[k] != v for k, v in result.items()):
                raise ValueError(
                    "Different physical or visual state on the repeated intervention"
                )
            if takeover is not None:
                return takeover(env, result, reset, positive, missed, base)
            result.update(previous)
        for label in labels:
            result[label] = {}
            with worker(run / label) as request:
                for which, snapshot in (("normal", positive), ("miss", missed)):
                    weights = request(src["instruction"])
                    first, q, readback = reset(snapshot)
                    if readback != result[which]:
                        raise ValueError("Changed intervention snapshot")
                    if matched:
                        result[label][which + "_lift_p"] = request(dict(lift=first))
                    cmds, advances = [], []
                    for t in range(result["budget"]):
                        if t % 4 == 0:
                            x = (first, q) if not t else observe(env)
                            block, event = request(x)
                            if event["advanced"]:
                                advances.append(t)
                        cmd = block[t % 4]
                        cmds.append(cmd)
                        env.take_action(cmd, action_type="qpos")
                        if env.eval_success:
                            break
                    np.save(out / f"{label}_{which}.npy", np.stack(cmds))
                    result[label][which] = dict(
                        checkpoint=weights,
                        steps=len(cmds),
                        success=bool(env.eval_success),
                        advances=advances,
                        terminal_dz=float((heights(env) - base).max()),
                    )
                    print(label, which, result[label][which], flush=True)
        save(path, result)
    finally:
        env.close_env()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--matched", action="store_true")
    p.add_argument(
        "--contact",
        action="store_true",
        help="Evaluate the contact-augmented policy on the original controls",
    )
    args = p.parse_args()
    root = args.root.resolve()
    init()
    probe(root, args.task, args.seed, args.matched, args.contact)
