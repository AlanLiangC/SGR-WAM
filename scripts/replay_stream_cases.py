"""Replay recorded OneFlow failures and label-changing ablations in RoboTwin.

Run under ROBOTWIN_PYTHON. No model calls or control changes. Measure only after
each recorded command, never during a simulator substep. Distances are in metres.
"""

import argparse
from pathlib import Path

import numpy as np
from sgr.e2e import read, write
from sgr.feedback.scenes import actuate, raw, reopen_native
from sgr.robotwin.scene import sha
from sgr.robotwin.simulator import init, observe


def measure(e, task):
    if task == "move_stapler_pad":
        pose = e.stapler.get_pose()
        vec = np.abs(pose.p - e.pad.get_pose().p)
        return [
            *vec,
            np.ptp(np.abs(pose.q)),
            e.robot.is_left_gripper_open(),
            e.robot.is_right_gripper_open(),
        ]
    if task == "put_object_cabinet":
        p = e.object.get_pose().p
        d = np.abs(p[:2] - np.asarray(e.cabinet.get_functional_point(0))[:2])
        return [*d, p[2] - e.origin_z, e.robot.is_right_gripper_open()]
    if task == "place_phone_stand":
        diff = np.asarray(
            e.phone.get_functional_point(0)
        ) - e.stand.get_functional_point(0)
        return [*np.abs(diff[:3]), e.is_left_gripper_open(), e.is_right_gripper_open()]
    if task == "turn_switch":
        return [e.switch.get_qlimits()[0, 1] - e.switch.get_qpos()[0]]
    if task == "place_can_basket":
        p = e.can.get_pose().p
        b = e.basket.get_pose().p
        return [
            b[2] - e.start_height,
            p[2] - e.object_start_height,
            np.abs(p - b).sum(),
            e.check_actors_contact("071_can", "110_basket"),
        ]
    if task == "scan_object":
        import transforms3d as t3d

        scanner = e.scanner.get_functional_point(0)
        axis = t3d.quaternions.quat2mat(scanner[-4:]) @ np.array([0, 0, -1])
        d = scanner[:3] - e.object.get_pose().p
        dist = d @ axis
        return [
            dist,
            np.abs(d - dist * axis).max(),
            e.is_left_gripper_close(),
            e.is_right_gripper_close(),
        ]
    raise ValueError(f"No measurement for {task}")


def replay(root, tag, r):
    case = f"{r['task']}-{r['start']}"
    src = root / "eval" / tag / case
    row = read(src.with_suffix(".json"))
    u = np.load(src.with_suffix(".npy"))
    if sha(u.tobytes()) != r["commands"] or row["commands"] != r["commands"]:
        raise ValueError("Changed commands")
    env, ref = reopen_native(root / "scenes/heldout" / r["task"] / str(r["start"]))
    try:
        if (
            ref["initial"] != row["initial"]
            or ref["rgb"] != r["rgb"]
            or ref["seed"] != row["seed"]
        ):
            raise ValueError("Changed opening")
        seq = []
        for i, a in enumerate(u):
            if env.eval_success:
                raise ValueError(f"Early success {i}")
            if not i % 8:
                observe(env)
                if not i and sha(raw(env).tobytes()) != r["rgb"]:
                    raise ValueError("Policy RGB differs")
            actuate(env, a.copy())
            seq.append(measure(env, r["task"]))
        if bool(env.eval_success) != r["success"] or env.take_action_cnt != r["steps"]:
            raise ValueError("Native result differs")
        return dict(
            case=case,
            tag=tag,
            steps=len(u),
            success=r["success"],
            seed=r["seed"],
            commands=r["commands"],
            observed=np.asarray(seq, dtype=float).tolist(),
        )
    finally:
        env.close_env(clear_cache=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rank", type=int)
    p.add_argument("world", type=int)
    args = p.parse_args()
    root = Path("runs/e2e-oneflow").resolve()
    out = Path("cache/streams/replays").resolve()
    jobs = []
    a, b = "heldout", "heldout-ablation"

    def rows(tag):
        doc = read(root / "reports" / f"{tag}.json")
        if not doc["verified"]:
            raise ValueError(tag)
        return doc["records"]

    for x, y in zip(rows(a), rows(b), strict=True):
        if (x["task"], x["start"], x["rgb"]) != (y["task"], y["start"], y["rgb"]):
            raise ValueError("Unpaired openings")
        if not x["success"] or x["success"] != y["success"]:
            jobs.append((a, x))
        if x["success"] != y["success"]:
            jobs.append((b, y))
    init()
    for tag, r in jobs[args.rank :: args.world]:
        result = replay(root, tag, r)
        print(result["case"], tag, result["steps"], result["success"], flush=True)
        write(out / tag / (result["case"] + ".json"), result)


if __name__ == "__main__":
    main()
