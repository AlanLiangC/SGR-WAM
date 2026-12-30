"""After a positive native result, freeze arm targets for two more simulated seconds."""

import argparse
import gc
from pathlib import Path

import numpy as np

from ..robotwin.scene import heights, save, sha
from ..robotwin.simulator import init, joints
from .scenes import actuate, read, reopen


def measure(env, initial):
    actors = [
        a
        for a in env.scene.get_all_actors()
        if a.get_name() not in ("wall", "ground", "table")
    ]
    if not actors:
        return None
    z = heights(env)[: len(actors)] - initial[: len(actors)]
    actor = int(np.argmax(z))
    obj = actors[actor]
    name = obj.get_name()
    q = joints(env)
    state = []
    snapshots = [
        round(t / env.scene.get_timestep()) for t in (0.0, 0.25, 0.5, 1.0, 2.0)
    ]
    for tick in range(snapshots[-1] + 1):
        if tick in snapshots:
            delta = heights(env)[actor] - initial[actor]
            links = set()
            for c in env.scene.get_contacts():
                parts = {b.entity.name for b in c.bodies}
                if name in parts and len(c.points):
                    links.update(parts.intersection(env.robot.gripper_name))
            state.append(
                {
                    "tick": tick,
                    "mm": round(float(delta * 1000), 3),
                    "links": sorted(links),
                }
            )
        if tick < snapshots[-1]:
            for j, side in enumerate(("left", "right")):
                env.robot.set_arm_joints(q[7 * j : 7 * j + 6], np.zeros(6), side)
                env.robot.set_gripper(float(q[7 * j + 6]), side)
            env.scene.step()
    return {
        "actor": actor,
        "timestep": float(env.scene.get_timestep()),
        "samples": state,
        "retained": all(s["mm"] >= 40 and len(s["links"]) >= 2 for s in state[1:]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/pursuit"))
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--field", action="store_true")
    a = p.parse_args()
    root = a.root.resolve()
    out = root / "retention"
    out.mkdir(exist_ok=True)
    jobs = []
    for subset in ("dev", "eval") if a.field else ("eval",):
        for f in sorted((root / subset / "follow").glob("*.json")):
            row = read(f)
            if row["success"] and row["interventions"]:
                if a.field:
                    anchor = read(
                        root / ("dev_anchor" if subset == "dev" else "anchor") / f.name
                    )
                    scene = Path(anchor["scene"]).resolve()
                else:
                    scene = root / "scenes/branch" / row["task"] / str(row["start"])
                jobs.append((f, scene, row))
    init()
    robot = None
    for f, scene, row in jobs[a.shard :: a.world]:
        if (out / f.name).exists():
            continue
        cmd = np.load(f.with_suffix(".npy"))
        if sha(cmd.tobytes()) != row["commands"]:
            raise ValueError("Changed motion")
        env, _ref = reopen(scene, robot)
        try:
            h = heights(env)
            z = []
            for u in cmd:
                actuate(env, u)
                z.append(heights(env) - h)
            with np.load(f.with_suffix(".npz")) as data:
                if (
                    not np.array_equal(z, data["dz"])
                    or not env.eval_success
                    or env.take_action_cnt != len(cmd)
                ):
                    raise ValueError("Positive result did not reproduce")
            test = measure(env, h)
            save(out / f.name, {"commands": row["commands"], "test": test})
            print("Stable", f.stem, test, flush=True)
            robot = env.robot
        finally:
            env.close_env(clear_cache=True)
            del env
            gc.collect()


if __name__ == "__main__":
    main()
