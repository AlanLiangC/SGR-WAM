"""Choose native starts before any policy run. Optional offline reference for diagnostics."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from ..robotwin.scene import physical, restore, save, sha
from ..robotwin.simulator import CAMERAS, init, joints, observe, setup

STUDY = os.getenv("SGR_FEEDBACK_STUDY", "feedback")
if STUDY not in {"feedback", "generalization"}:
    raise ValueError("Unknown feedback study")
CONFIG = Path(__file__).resolve().parents[2] / "configs" / f"{STUDY}.json"


def read(path):
    return json.loads(path.read_text())


def cohort(split, config=CONFIG):
    cfg = read(config)
    spec = cfg["cohorts"][split]
    a, b = cfg["recovery_tasks"], cfg["transfer_tasks"]
    if set(a) & set(b):
        raise ValueError("Held-out recovery tasks overlap the training tasks")
    manifest = read(config.parents[1] / "cache/rt50/index.json")
    tasks = {
        "all": manifest["tasks"],
        "recovery": a,
        "both": a + b,
        "challenge": cfg.get("challenge_tasks", []),
    }[spec["tasks"]]
    if not tasks or (spec["tasks"] == "challenge" and not set(tasks) <= set(a + b)):
        raise ValueError("Invalid study cohort")
    if not set(tasks) <= set(manifest["tasks"]) or len(set(tasks)) != len(tasks):
        raise ValueError("Invalid task split")
    for i in range(spec["count"]):
        for task in tasks:
            yield {
                "task": task,
                "start": spec["first"] + 100 * i,
                "split": split,
                "language": spec["language"],
                "transfer": task in b,
            }


def location(root, job):
    return root / "scenes" / job["split"] / job["task"] / str(job["start"])


def raw(env):
    return np.stack([env.now_obs["observation"][k]["rgb"] for k in CAMERAS])


def canonical(env, snapshot):
    # PhysX can renormalize quaternions on unpack. Compare the exact bytes
    # seen after a restore of the original bytes in every arm of the study.
    restore(env, (snapshot["physics"].tobytes(), snapshot["q"]))
    observe(env)
    if env.check_success():
        raise RuntimeError("Reference solved before control")
    return {k: sha(v.tobytes()) for k, v in physical(env).items()}


def actuate(env, command):
    """Defer the intermediate graphics syncs, preserving every TOPP step and check."""
    if env.crazy_random_light or env.render_freq:
        return env.take_action(command, action_type="qpos")
    original = vars(env).get("_update_render")
    render = env._update_render
    env._update_render = lambda: render() if env.eval_success else None
    try:
        env.take_action(command, action_type="qpos")
    finally:
        if original is None:
            del env._update_render
        else:
            env._update_render = original


def get_plan(env, job):
    from generate_episode_instructions import generate_episode_descriptions

    commands = []
    env._take_picture = lambda: commands.append(joints(env))
    try:
        result = env.play_once()
    except IndexError as exc:
        # Some native planners index an empty action list after failed IK.
        # Keep this seed in the rejection log, outside every policy loop.
        raise ValueError(f"Native expert could not produce actions: {exc}") from exc
    finally:
        del env._take_picture
    if not env.plan_success or not env.check_success():
        raise ValueError("Unsuccessful plan")
    desc = generate_episode_descriptions(job["task"], [result["info"]], 100)[0]
    prompt = desc[job["language"]][0]
    return np.stack(commands[1:]), prompt


def build(root, job, robot, *, diagnostic=False):
    from envs.utils.create_actor import UnStableError

    target = location(root, job)
    target.mkdir(parents=True, exist_ok=True)
    if (target / "scene.json").exists():
        row = read(target / "scene.json")
        if any(row[k] != val for k, val in job.items()):
            raise ValueError("Split changed")
        return robot
    rejected = []
    for seed in range(job["start"], job["start"] + 80):
        try:
            env = setup(job["task"], seed, robot)
        except UnStableError:
            rejected.append("unstable")
            continue
        try:
            robot = env.robot
            try:
                plan, instruction = get_plan(env, job)
            except (ValueError, AssertionError, UnStableError) as exc:
                rejected.append(str(exc))
                continue
            env.close_env()
            setup(job["task"], seed, env=env)
            if env.eval_success or env.check_success():
                rejected.append("already solved")
                continue
            observe(env)
            snapshot = physical(env)
            # The first frame after setup may still show a stale render.
            # All arms of an experiment start from a restored state.
            restored = canonical(env, snapshot)
            rgb, _ = observe(env)
            original = raw(env)
            np.savez(target / "initial.npz", **snapshot)
            keep = job["split"] == "train" or diagnostic
            if diagnostic:
                np.save(target / "rgb.npy", original)
            if keep:
                np.save(target / "plan.npy", plan)
            row = dict(
                **job,
                seed=seed,
                instruction=instruction,
                plan=sha(plan.tobytes()) if keep else None,
                rejected=rejected,
                rgb=sha(original.tobytes()),
                small_rgb=sha(rgb.tobytes()),
                initial={k: sha(v.tobytes()) for k, v in snapshot.items()},
                restored=restored,
                limit=int(env.step_lim),
                expert_success=True,
            )
            save(target / "scene.json", row)
            print(
                "Scene",
                job["split"],
                job["task"],
                seed,
                len(plan),
                instruction,
                flush=True,
            )
            return robot
        finally:
            env.close_env(clear_cache=True)
    raise RuntimeError((job, rejected))


def _prepare(path, robot):
    from unittest.mock import patch

    from envs.robot.robot import CuroboPlanner

    row = read(path / "scene.json")
    if not row["expert_success"] or row["seed"] != row["start"] + len(row["rejected"]):
        raise ValueError("Invalid reference")
    # No expert replanning on archived scenes. The native gripper schedule is
    # stateless, qpos execution uses the separate, unmodified TOPP controller.
    with patch.object(CuroboPlanner, "__init__", lambda self, *a, **kw: None):
        env = setup(row["task"], row["seed"], robot)
    if "arm_tag" in env.check_success.__code__.co_names and not hasattr(env, "arm_tag"):
        # A few native judges initialize arm_tag and origin_z only inside
        # play_once. Run their own initialization up to, but excluding, the
        # first grasp. No actions, IK solution or metadata go to the policy.
        class JudgeReady(Exception):
            pass

        with patch.object(env, "grasp_actor", side_effect=JudgeReady):
            try:
                env.play_once()
            except JudgeReady:
                pass
            else:
                raise RuntimeError("Unexpected expert setup")
        if not hasattr(env, "arm_tag"):
            raise RuntimeError("Missing native judge state")
    env.set_instruction(instruction=row["instruction"])
    return env, row


def reopen_native(path, robot=None):
    """Start a policy on the settled demo_clean scene. Never unpack a PhysX state."""
    env, ref = _prepare(path, robot)
    if env.take_action_cnt or env.eval_success or env.check_success():
        raise RuntimeError(
            "Native setup performed an action or already solved the task"
        )
    # Advance the renderer twice, without stepping the physics clock.
    observe(env)
    rgb, _ = observe(env)
    actual = {k: sha(v.tobytes()) for k, v in physical(env).items()}
    if any(actual[k] != ref["initial"][k] for k in ("poses", "q", "camera")):
        raise ValueError(f"Native pose, joints or camera changed at {path}")
    if int(env.step_lim) != ref["limit"]:
        raise ValueError("Native action budget changed")
    return env, dict(
        ref, initial=actual, rgb=sha(raw(env).tobytes()), small_rgb=sha(rgb.tobytes())
    )


def reopen(path, robot=None):
    """Legacy snapshot experiment only. Restoring can move initially resting props."""
    env, row = _prepare(path, robot)
    with np.load(path / "initial.npz") as f:
        initial = dict(f)
    if {k: sha(v.tobytes()) for k, v in initial.items()} != row["initial"]:
        raise ValueError("Damaged snapshot")
    if canonical(env, initial) != row.get("restored", row["initial"]):
        raise ValueError("Changed physical state after restoring reference")
    observe(env)
    if sha(raw(env).tobytes()) != row["rgb"] or int(env.step_lim) != row["limit"]:
        raise ValueError("Initial view or time limit differs")
    return env, row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/feedback"))
    p.add_argument(
        "--split", nargs="+", choices=tuple(read(CONFIG)["cohorts"]), required=True
    )
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--count", type=int)
    p.add_argument("--offset", type=int, default=0)
    args = p.parse_args()
    root = args.root.resolve()
    jobs = [j for s in args.split for j in cohort(s)]
    init()
    robot = None
    for job in jobs[args.offset : args.count][args.shard :: args.world]:
        robot = build(root, job, robot)


if __name__ == "__main__":
    main()
