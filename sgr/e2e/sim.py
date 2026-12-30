"""RoboTwin 2.0 subprocess. Never send the judge, task ID or expert plan to a policy."""

import argparse
import gc
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

from ..feedback.evaluate import rollout
from ..feedback.scenes import get_plan, location, raw, reopen_native
from ..large.replay import video
from ..robotwin.scene import physical, sha
from ..robotwin.simulator import init, observe, setup
from . import INDEX, RUN, digest, read, write

CONF = Path("configs/e2e.json")


def jobs(cfg, panel):
    spec = cfg[panel]
    tasks = read(INDEX)["tasks"]
    names = tasks if spec["tasks"] == "all" else spec["tasks"]
    if not set(names) <= set(tasks) or len(names) != len(set(names)):
        raise ValueError("Invalid evaluation tasks")
    held = read(Path("configs/generalization.json"))["transfer_tasks"]
    return [
        {
            "task": t,
            "start": spec["start"] + 100 * j,
            "language": "unseen",
            "split": panel,
            "transfer": t in held,
        }
        for j in range(spec["count"])
        for t in names
    ]


def case(job):
    return f"{job['task']}-{job['start']}"


def distribute(refs, world):
    """Assign long rollouts first. Use only native step limits, never results."""
    if world < 1:
        raise ValueError("Expected a positive worker count")
    cap = (len(refs) + world - 1) // world
    assigned = [[] for _ in range(world)]
    load = [0] * world
    for name in sorted(refs, key=lambda key: (-refs[key]["limit"], key)):
        worker = min(
            (i for i in range(world) if len(assigned[i]) < cap),
            key=lambda i: (load[i], len(assigned[i]), i),
        )
        assigned[worker].append(name)
        load[worker] += refs[name]["limit"]
    return assigned


def build_native(root, job, robot):
    from envs.utils.create_actor import UnStableError

    path = location(root, job) / "scene.json"
    if path.is_file():
        if any(read(path)[k] != v for k, v in job.items()):
            raise ValueError("Changed scene specification")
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
                _, prompt = get_plan(env, job)
            except (ValueError, AssertionError, UnStableError) as error:
                rejected.append(str(error))
                continue
            # A few native judges initialize arm_tag during play_once. Reset
            # physical state from the seed before checking the initial judge.
            env.close_env()
            setup(job["task"], seed, env=env)
            observe(env)
            rgb, _ = observe(env)
            if env.eval_success or env.check_success():
                rejected.append("already solved")
                continue
            initial = {k: sha(v.tobytes()) for k, v in physical(env).items()}
            pixels = sha(raw(env).tobytes())
            limit = int(env.step_lim)
            write(
                path,
                dict(
                    **job,
                    seed=seed,
                    instruction=prompt,
                    expert_success=True,
                    limit=limit,
                    rejected=rejected,
                    initial=initial,
                    rgb=pixels,
                    small_rgb=sha(rgb.tobytes()),
                    opening="direct",
                ),
            )
            print("Verified native expert", case(job), seed, prompt, flush=True)
            return robot
        finally:
            env.close_env(clear_cache=True)
    raise RuntimeError(f"No valid expert in {job}: {rejected}")


def play(root, job, tag, request, robot):
    env, scene = reopen_native(location(root, job), robot)
    try:
        if any(scene[k] != v for k, v in job.items()) or scene["opening"] != "direct":
            raise ValueError("Unexpected evaluation input")
        row, data, frames = rollout(env, scene, request, "normal")
        row.update(
            tag=tag,
            opening="direct",
            corrected=any(e.get("corrected", False) for e in row["events"]),
            resets=[e["step"] for e in row["events"] if e["retry"]],
        )
        out = root / "eval" / tag / case(job)
        video(out.with_suffix(".mp4"), np.stack(frames), 6.25)
        np.save(out.with_suffix(".npy"), data["commands"])
        row["recording"] = digest(out.with_suffix(".mp4"))
        write(out.with_suffix(".json"), row)
        print(tag, case(job), row["success"], row["steps"], flush=True)
        return env.robot
    finally:
        env.close_env(clear_cache=True)
        gc.collect()


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", choices=("monitor", "heldout"), required=True)
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--world", type=int, required=True)
    p.add_argument("--pipe", type=int)
    p.add_argument("--tag")
    args = p.parse_args()
    root = RUN.resolve()
    cases = jobs(read(CONF), args.panel)
    conn = Connection(args.pipe) if args.pipe is not None else None
    if conn is None:
        cases = cases[args.rank :: args.world]
    else:
        by_name = {case(job): job for job in cases}
        assigned = conn.recv()
        if len(assigned) != len(set(assigned)):
            raise ValueError("Repeated rollout in worker assignment")
        cases = [by_name[name] for name in assigned]
    init()
    robot = None

    def request(message):
        conn.send(("policy", message))
        return conn.recv()

    for job in cases:
        if conn is None:
            robot = build_native(root, job, robot)
        else:
            robot = play(root, job, args.tag, request, robot)
            conn.send(("case", case(job)))
    if conn is not None:
        conn.send(("done", len(cases)))
        conn.close()


if __name__ == "__main__":
    run()
