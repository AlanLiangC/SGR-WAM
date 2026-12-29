"""RoboTwin demonstration collection, paired physical resets and closed-loop rollouts."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .simulator import CAMERAS, init, joints, observe, plan, setup


def sha(x):
    return hashlib.sha256(x).hexdigest()


def save(path, row):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def heights(env):
    objects = [
        a
        for a in env.scene.get_all_actors()
        if a.get_name() not in ("wall", "ground", "table")
    ]
    objects += [
        a
        for a in env.scene.get_all_articulations()
        if a not in (env.robot.left_entity, env.robot.right_entity)
    ]
    return np.array(
        [
            float(
                (
                    obj.get_root_pose()
                    if hasattr(obj, "get_root_pose")
                    else obj.get_pose()
                ).p[2]
            )
            for obj in objects
        ]
    )


def state(env):
    return env.scene.physx_system.pack(), joints(env)


def physical(env):
    # PhysX also packs articulation drives. Include fixed actors and camera matrices separately.
    obs = env.now_obs["observation"]
    scene = [np.r_[a.get_pose().p, a.get_pose().q] for a in env.scene.get_all_actors()]
    poses = np.stack(scene)
    camera = np.concatenate(
        [obs[k][m].ravel() for k in CAMERAS for m in ("intrinsic_cv", "extrinsic_cv")]
    )
    return dict(
        physics=np.frombuffer(env.scene.physx_system.pack(), dtype=np.uint8),
        poses=poses,
        camera=camera,
        q=joints(env),
    )


def restore(env, snapshot):
    data, q = snapshot
    env.scene.physx_system.unpack(data)
    # Contact reports survive unpack. Refresh them outside the episode,
    # then restore the exact saved pose, velocity and drive state again.
    env.scene.step()
    env.scene.physx_system.unpack(data)
    env.robot.left_gripper_val, env.robot.right_gripper_val = map(float, q[6::7])
    env.eval_success = env.stage_success_tag = False
    env.take_action_cnt = 0
    if not np.array_equal(joints(env), q):
        raise ValueError("Joint target mismatch during reset")


def measure_reset(env, snapshot, initial):
    restore(env, snapshot)
    rgb, q = observe(env)
    actual = physical(env)
    for k in actual:
        if actual[k].tobytes() != initial[k].tobytes():
            raise ValueError(f"Mismatch after restoring {k} at the same seed")
    if env.check_success():
        raise ValueError("Task already solved at reset")
    return rgb, q


def run_expert(env, commands):
    h = heights(env)
    records = []
    for a in commands:
        rgb, q = observe(env)
        records.append((rgb, q, a, heights(env) - h))
        env.take_action(a, action_type="qpos")
        if env.eval_success:
            break
    if not env.eval_success:
        raise ValueError("Native qpos expert replay failed")
    return dict(
        zip(("rgb", "q", "action", "dz"), map(np.stack, zip(*records)), strict=True)
    )


def collect(env, task, seed, path):
    start = state(env)
    commands, sentence = plan(env)
    env.set_instruction(instruction=sentence)
    restore(env, start)
    observe(env)
    initial = physical(env)
    print("Initial", task, seed, len(commands), sentence, flush=True)
    demo = run_expert(env, commands)
    print("Expert qpos success", len(demo["q"]), flush=True)
    fresh, q = measure_reset(env, start, initial)
    # Independent control; always rewind after it, including the task latches.
    control = [q]
    for a in demo["action"][:4]:
        env.take_action(a, action_type="qpos")
        control.append(joints(env))
    np.testing.assert_array_equal(np.stack(control), demo["q"][:5])
    path.mkdir(parents=True, exist_ok=True)
    np.savez(
        path / "initial.npz",
        **initial,
        rgb=demo["rgb"][0],
        fresh=fresh,
        control=control,
    )
    np.savez(path / "expert.npz", **demo)
    np.save(path / "plan.npy", commands)
    record = dict(
        task=task,
        seed=seed,
        suite="demo_clean",
        instruction=sentence,
        expert_success=True,
        size=len(demo["q"]),
        max_steps=int(env.step_lim),
        trace_sha256=sha((path / "expert.npz").read_bytes()),
        initial={k: sha(v.tobytes()) for k, v in initial.items()},
        rgb_sha256=sha(demo["rgb"][0].tobytes()),
        control_q_max=0.0,
        rerender_mae=float(np.abs(fresh.astype(float) - demo["rgb"][0]).mean()),
    )
    save(path / "expert.json", record)
    print("Collected", record, flush=True)
    return start, initial, demo, commands, record


def serve(env, root, args, example):
    from .policy_client import evaluate

    start, initial, demo, commands, record = example
    for model in args.models:
        deadline = time.monotonic() + args.wait
        while not (model / "policy.json").is_file() or (
            args.fit and not (model / "after.npz").is_file()
        ):
            if time.monotonic() > deadline:
                raise TimeoutError(model)
            time.sleep(1)
        evaluate(env, root, model, record, start, initial, demo, args)


def revisit(args, path, robot):
    # Reopen the original task asset and restore the actual saved scene, not a replanned demonstration.
    root = path.parent
    record = json.loads(path.read_text())
    if record["task"] != args.task or record["trace_sha256"] != sha(
        (root / "expert.npz").read_bytes()
    ):
        raise ValueError("Changed training scene")
    with np.load(root / "initial.npz") as z:
        initial = {k: z[k] for k in record["initial"]}
    if any(sha(x.tobytes()) != record["initial"][k] for k, x in initial.items()):
        raise ValueError("Changed training state")
    with np.load(root / "expert.npz") as z:
        demo = dict(z)
    env = setup(args.task, record["seed"], robot)
    try:
        env.set_instruction(instruction=record["instruction"])
        start = (initial["physics"].tobytes(), initial["q"])
        measure_reset(env, start, initial)
        serve(env, root, args, (start, initial, demo, None, record))
    finally:
        env.close_env(clear_cache=True)
    return env.robot


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--models", type=Path, nargs="*", default=[])
    p.add_argument("--fit", action="store_true")
    p.add_argument("--revisit", action="store_true")
    p.add_argument(
        "--paired",
        action="store_true",
        help="Revisit one training and three test snapshots per task",
    )
    p.add_argument("--resets", action="store_true")
    p.add_argument(
        "--open-wide",
        action="store_true",
        help="Open fully instead of preserving the approach aperture",
    )
    p.add_argument("--wait", type=int, default=1800)
    p.add_argument("--split", choices=("train", "val", "test"), default="train")
    p.add_argument("--attempts", type=int, default=12)
    args = p.parse_args()
    args.out = args.out.resolve()
    args.models = [x.resolve() for x in args.models]
    init()
    if args.revisit:
        if args.fit or len(args.models) != 1:
            p.error("Provide a joint model to revisit saved scenes")
        robot = None
        for fold in ("train", "test") if args.paired else (args.split,):
            count = 3 if args.paired and fold == "test" else 1
            for _ in range(args.wait):
                paths = sorted((args.out / fold / args.task).glob("*/expert.json"))
                if len(paths) >= count:
                    break
                time.sleep(1)
            if len(paths) < count:
                raise TimeoutError(fold)
            for path in paths:
                robot = revisit(args, path, robot)
        return
    robot = None
    from envs.utils.create_actor import UnStableError

    for first in args.seeds:
        rejected = []
        for seed in range(first, first + args.attempts):
            root = args.out / args.split / args.task / str(seed)
            if (root / "expert.json").exists():
                raise FileExistsError(root)
            try:
                env = setup(args.task, seed, robot)
            except UnStableError:
                rejected.append([seed, "unstable"])
                continue
            try:
                try:
                    example = collect(env, args.task, seed, root)
                except (ValueError, AssertionError) as error:
                    if str(error) not in (
                        "No successful expert plan",
                        "Native qpos expert replay failed",
                        "target_pose cannot be None for move action.",
                    ):
                        raise
                    rejected.append([seed, str(error)])
                    print("Rejected by expert", seed, error, flush=True)
                    continue
                save(
                    root / "selection.json",
                    dict(start=first, seed=seed, rejected=rejected),
                )
                if args.resets:
                    from .recovery import interventions

                    interventions(env, root, *example, open_wide=args.open_wide)
                if args.models:
                    serve(env, root, args, example)
                break
            finally:
                robot = env.robot
                env.close_env(clear_cache=True)
        else:
            raise RuntimeError(f"No feasible expert in {rejected}")


if __name__ == "__main__":
    main()
