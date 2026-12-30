"""Native full-task control, driven exclusively by live three-camera observations."""

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

from ..robotwin.policy_client import worker
from ..robotwin.scene import measure_reset, save, sha
from ..robotwin.simulator import CAMERAS, init, observe, setup
from .replay import video


def run(env, request, prompt, weights, callback=None, *, budget=None):
    env.set_instruction(instruction=prompt)
    if request(prompt) != weights:
        raise ValueError("Changed checkpoint")
    events, actions, frames = [], [], []
    limit = int(env.step_lim)
    if budget is not None:
        limit = min(limit, budget)
    while not env.eval_success and len(actions) < limit:
        obs = env.get_obs()
        rgb = [obs["observation"][cam]["rgb"] for cam in CAMERAS]
        q = np.asarray(obs["joint_action"]["vector"], np.float32)
        frames.append(
            np.stack(
                [cv2.resize(x, (320, 240), interpolation=cv2.INTER_AREA) for x in rgb]
            )
        )
        if callback:
            callback(len(actions), limit, frames[-1], events)
        block, event = request((rgb, q))
        if block.shape != (8, 14) or not np.isfinite(block).all():
            raise ValueError("Invalid action block")
        events.append(event)
        for cmd in block:
            env.take_action(cmd, action_type="qpos")
            actions.append(cmd)
            if env.eval_success or len(actions) == limit:
                break
    if not actions or len(actions) != env.take_action_cnt:
        raise ValueError("Unexpected step counter")
    last = env.get_obs()["observation"]
    frames.append(
        np.stack(
            [
                cv2.resize(last[k]["rgb"], (320, 240), interpolation=cv2.INTER_AREA)
                for k in CAMERAS
            ]
        )
    )
    return (
        {
            "success": bool(env.eval_success),
            "steps": len(actions),
            "limit": limit,
            "events": events,
            "instruction": prompt,
            "weights": weights,
        },
        np.stack(actions),
        np.stack(frames),
    )


def archived(env, source, task, seed):
    control = json.loads((source / "expert.json").read_text())
    if (control["task"], control["seed"], control["suite"]) != (
        task,
        seed,
        "demo_clean",
    ):
        raise ValueError("Incorrect scene archive")
    with np.load(source / "initial.npz") as z:
        initial = {k: z[k] for k in control["initial"]}
    if not control["expert_success"] or any(
        sha(a.tobytes()) != control["initial"][k] for k, a in initial.items()
    ):
        raise ValueError("Invalid expert control")
    fresh, _ = measure_reset(env, (initial["physics"].tobytes(), initial["q"]), initial)
    if sha(fresh.tobytes()) != control["rgb_sha256"]:
        raise ValueError("Changed initial RGB")
    return control["instruction"], {
        "control": control["trace_sha256"],
        "first_rgb": control["rgb_sha256"],
    }


def fresh_scene(task, seed, robot=None, *, fixed=False, language="seen"):
    """Follow RoboTwin's expert check. Never use the policy outcome to accept a seed."""
    from envs.utils.create_actor import UnStableError
    from generate_episode_instructions import generate_episode_descriptions

    rejected = []
    env = None
    for candidate in [seed] * 6 if fixed else range(seed, seed + 80):
        try:
            env = setup(task, candidate, robot if env is None else None, env=env)
            result = env.play_once()
            if not env.plan_success or not env.check_success():
                raise ValueError("Expert failed")
            desc = generate_episode_descriptions(task, [result["info"]], 100)
            prompt = desc[0][language][0]
            env.close_env()
            # Some native task judges use metadata initialized in play_once.
            setup(task, candidate, env=env)
            rgb, _ = observe(env)
            if env.eval_success or env.check_success():
                raise ValueError("Task already solved at reset")
            return (
                env,
                candidate,
                prompt,
                {
                    "first_rgb": sha(rgb.tobytes()),
                    "rejected": rejected,
                    "expert_success": True,
                },
            )
        except (UnStableError, IndexError, ValueError, AssertionError) as exc:
            print(
                "Rejected before policy execution",
                task,
                candidate,
                repr(exc),
                flush=True,
            )
            if env is not None:
                env.close_env()
            rejected.append(candidate)
    raise RuntimeError(f"No successful expert plan for {task} from {seed}")


def trial(
    info,
    task,
    seed,
    out,
    request,
    source=None,
    episode=None,
    callback=None,
    *,
    direct=False,
):
    if task not in info["tasks"]:
        raise ValueError("Task absent from training manifest")
    start = seed
    native = info.get("format") in ("sgr-completion-v1", "sgr-e2e-1")
    direct = direct or native
    reference = source and (source / "scene.json").is_file()
    if source and direct and not reference:
        raise ValueError(
            "Direct evaluation requires a scene.json or a new task and seed"
        )
    if reference:
        from ..feedback.scenes import reopen, reopen_native

        env, scene = (reopen_native if direct else reopen)(source)
        if (scene["task"], scene["seed"]) != (task, seed):
            env.close_env()
            raise ValueError("Different reference scene")
        prompt = scene["instruction"]
        metadata = {
            "first_rgb": scene["rgb"],
            "rejected": scene["rejected"],
            "expert_success": True,
            "language": scene["language"],
            "reference_split": scene["split"],
            "opening": "direct" if direct else "snapshot",
        }
    elif source:
        env = setup(task, seed)
    else:
        env, seed, prompt, metadata = fresh_scene(
            task, seed, language="unseen" if native else "seen"
        )
        metadata["opening"] = "direct"
    try:
        if source and not reference:
            prompt, metadata = archived(env, source, task, seed)
        name = str(episode) if episode else f"{task}-{seed}"
        if (out / (name + ".json")).exists():
            raise FileExistsError(name)
        row, commands, frames = run(
            env, request, prompt, info["weights_sha256"], callback
        )
        if native and reference and sha(frames[0].tobytes()) != scene["rgb"]:
            raise ValueError("Different live first frame")
        if native:
            metadata["first_rgb"] = sha(frames[0].tobytes())
            metadata["language"] = "unseen"
            metadata["commands"] = sha(commands.tobytes())
        row.update(
            task=task,
            seed=seed,
            requested_seed=start,
            epoch=info.get("rolling_epoch", info["epoch"]),
            step=info.get("rolling_step", info["step"]),
            time=time.time(),
            score=float(row["success"]),
            **metadata,
        )
        if callback:
            callback(row["steps"], row["limit"], frames[-1], row["events"])
        np.save(out / (name + ".npy"), commands)
        video(out / (name + ".mp4"), frames, 6.25)
        save(out / (name + ".json"), row)
        print("RoboTwin", task, seed, row["success"], row["steps"], flush=True)
        return row
    finally:
        env.close_env()


def interactive(model, info):
    from web.common import command, progress

    folder, cfg = command()
    if cfg["benchmark"] != "RoboTwin" or cfg["suite"] != "demo_clean":
        raise ValueError("Expected RoboTwin demo_clean")
    task, seed = cfg["task"], cfg["seed"]
    correction = info.get("adaptation")
    spatial = info.get("format") == "sgr-completion-v1"
    e2e = info.get("format") == "sgr-e2e-1"
    feedback = info.get("format") in (
        "sgr-feedback-v3",
        "sgr-feedback-v4",
        "sgr-feedback-v5",
    )
    label = "SGR-WAM · Visual recovery" if correction else "SGR-WAM 228M"
    if feedback:
        label = "SGR-WAM · 滚动动作" if info.get("rolling") else "SGR-WAM · 接触反馈"
        if info.get("language"):
            label = (
                "SGR-WAM · V5 常规优先"
                if info.get("stalled_only")
                else "SGR-WAM · V5 指令核验"
            )
    if spatial:
        label = "SGR-WAM · 空间校正与恢复"
    if e2e:
        label = "SGR-WAM · 端到端滚动"
    size = (
        info["bytes"]
        if spatial or e2e
        else (model / "policy.safetensors").stat().st_size
    )
    if correction:
        size += (model / correction["base"] / "policy.safetensors").stat().st_size
    save(
        folder / "weights.json",
        {
            "name": label,
            "step": info.get("rolling_step", info["step"]),
            "epoch": info.get("rolling_epoch", info["epoch"]),
            "taskSplit": "seen",
            "revision": info["weights_sha256"],
            "policyRevision": sha((model / "policy.json").read_bytes()),
            "source": "project",
            "path": str(model),
            "bytes": size,
            "adaptEpoch": info.get("adapt_epoch"),
            "baseRevision": correction["base_digest"]
            if correction
            else info.get("release"),
            "downloadBytes": 0,
            "files": len(info["components"]) if spatial else (4 if correction else 2),
            "parameters": info["parameters"] + info.get("rolling_parameters", 0),
            "period": 8,
        },
    )
    bank = Path(os.environ["SGR_ROOT"]) / "runs/rt"
    prior = []
    with worker(model) as request:
        for episode in range(1, cfg["episodes"] + 1):
            source = next(
                (
                    bank / g / task / str(seed)
                    for g in ("scenes/train", "scenes/test", "confirm/test")
                    if (bank / g / task / str(seed) / "expert.json").is_file()
                ),
                None,
            )
            if feedback or spatial or e2e:
                # Use the archived seed and instruction, never its PhysX
                # restore. New interactive trials start on the settled scene.
                source = None
                studies = (
                    ("field", "pursuit") if spatial else ("feedback", "generalization")
                )
                if e2e:
                    studies = ("e2e",)
                archives = (bank.parent / k / "scenes" for k in studies)
                for p in (
                    p
                    for base in archives
                    for p in base.glob(f"*/{task}/{seed // 100 * 100}/scene.json")
                ):
                    row = json.loads(p.read_text())
                    if row["task"] == task and row["seed"] == seed:
                        source = p.parent
                        break
            progress(
                folder, "校验开局" if source else "验证专家可解性", episode=episode
            )

            def preview(step, limit, rgb, events, episode=episode):
                head, left, right = rgb
                frame = np.hstack(
                    [cv2.resize(head, (640, 480)), np.vstack([left, right])]
                )
                tmp = folder / "preview.jpg"
                if not cv2.imwrite(str(tmp), frame[:, :, ::-1]):
                    raise OSError("Failed to write preview")
                tmp.replace(folder / "live.jpg")
                save(
                    folder / "decisions.json",
                    prior + [dict(x, episode=episode) for x in events],
                )
                progress(
                    folder,
                    "仿真中",
                    episode=episode,
                    step=step,
                    limit=limit,
                    unit="动作",
                    frame=time.time_ns(),
                )

            row = trial(
                info,
                task,
                seed,
                folder,
                request,
                source,
                episode,
                preview,
                direct=feedback or spatial or e2e,
            )
            prior.extend(dict(x, episode=episode) for x in row["events"])
            seed = row["seed"] + 1


def intervention(info, task, seed, source, out, mode, request):
    from ..robotwin.probe import probe
    from ..robotwin.scene import heights

    control = json.loads((source / "expert.json").read_text())
    if not control["expert_success"] or out.parent.name != mode:
        raise ValueError(
            "Expected a verified control and the corresponding intervention directory"
        )

    def takeover(env, reference, reset, positive, missed, base):
        if not reference["eligible"]:
            raise ValueError("No verified recoverable miss")
        name = f"{task}-{seed}"
        for key, snapshot in (("normal", positive), ("miss", missed)):
            folder = (
                out if key == "miss" else out.parents[1] / ("normal_" + mode) / out.name
            )
            folder.mkdir(parents=True, exist_ok=True)
            _, _, readback = reset(snapshot)
            if readback != reference[key]:
                raise ValueError("Different takeover state")
            row, cmds, frames = run(
                env,
                request,
                control["instruction"],
                info["weights_sha256"],
                budget=reference["budget"],
            )
            row.update(
                task=task,
                seed=seed,
                epoch=info["epoch"],
                step=info["step"],
                time=time.time(),
                intervention=mode,
                branch=key,
                reference=reference,
                first_gripper_commands=cmds[0, 6::7].tolist(),
                terminal_dz=float((heights(env) - base).max()),
            )
            np.save(folder / (name + ".npy"), cmds)
            video(folder / (name + ".mp4"), frames, 6.25)
            save(folder / (name + ".json"), row)
            print(
                mode,
                seed,
                key,
                row["success"],
                row["steps"],
                row["first_gripper_commands"],
                flush=True,
            )

    probe(source.parents[3], task, seed, mode == "matched", takeover=takeover)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path)
    mode.add_argument("--web", action="store_true")
    mode.add_argument("--task")
    p.add_argument("--seed", type=int, default=980000)
    p.add_argument("--out", type=Path)
    p.add_argument("--intervention", choices=("matched", "opened"))
    a = p.parse_args()
    if a.intervention and not a.source:
        p.error("--intervention requires an archived scene")
    model = a.model.resolve()
    info = json.loads((model / "policy.json").read_text())
    if a.web:
        init()
        return interactive(model, info)
    if not a.out:
        p.error("A result directory is required")
    source = a.source.resolve() if a.source else None
    task, seed = a.task, a.seed
    if source:
        file = "scene.json" if (source / "scene.json").exists() else "expert.json"
        control = json.loads((source / file).read_text())
        task, seed = control["task"], control["seed"]
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    init()
    with worker(model) as request:
        if a.intervention:
            return intervention(info, task, seed, source, out, a.intervention, request)
        trial(info, task, seed, out, request, source)


if __name__ == "__main__":
    main()
