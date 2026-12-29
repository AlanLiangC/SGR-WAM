"""Replay controls and autonomous policies in the same reconstructed training scene."""

import json
from copy import deepcopy
from pathlib import Path

import h5py
import numpy as np

from ..data import training_example
from ..observations import demo_images, joint_action, observation, read_joints
from ..policy import Bundle, Policy
from .main import location, write


def recorded_commands(root, task, demo, actions, q):
    """Check the source of the full, generated command sequence before playback."""
    check = json.loads((root / "check.json").read_text())
    model = json.loads((root / "policy.json").read_text())
    if (
        model["fit_demo"] != [task, demo]
        or check["options"]["trace"]
        or check["checkpoint"] != model["weights_sha256"]
    ):
        raise ValueError("Expected a checkpoint fitted to this source HDF5")
    with np.load(root / "after.npz", allow_pickle=False) as data:
        pred = data["action"]
        if (
            not np.array_equal(data["target"], actions)
            or not np.array_equal(data["q"], q)
            or pred.shape != actions.shape
            or not np.isfinite(pred).all()
            or not np.isclose(np.abs(pred - actions).mean(), check["after"]["mae"])
        ):
            raise ValueError("Mismatched predictions or demonstration")
    return pred, check["checkpoint"]


def scene_for(args, scene):
    """Apply only the declared simulator fixture, before any policy is loaded."""
    path = Path(__file__).resolve().parents[2] / "configs" / "fit_scenes.json"
    (definition,) = [
        e
        for e in json.loads(path.read_text())
        if (e["task"], e["demo"], e["seed"], e["layout"])
        == (args.task, args.demo, args.seed, args.start)
    ]
    changes = deepcopy(definition["objects"])
    for group in ("Geometry", "Rigid"):
        for objects in scene.get(group, {}).values():
            for obj in objects:
                update = changes.pop(obj.get("label"), {})
                if update.keys() - {"default_pos", "default_ori", "category_idx"}:
                    raise ValueError("Expected only pose and asset changes")
                obj.update(update)
    if changes:
        raise ValueError(f"Unmatched scene labels {list(changes)}")
    return scene


class FitBatch:
    def __init__(self, args, manager, jobs):
        self.args = args
        meta = json.loads((args.base / "semantic.json").read_text())
        ep = training_example(meta, args.task, args.demo)
        self.demo = ep["id"]
        self.sentence = meta["sentences"][ep["text"]]
        with h5py.File(ep["path"]) as data:
            self.actions = read_joints(data, "action")
            if args.mode == "fitcheck":
                self.q = read_joints(data, "state")
                self.initial = demo_images(data, [0])[0]
        scene = scene_for(args, manager.get_seed_scene_info(args.start))
        manager.get_seed_scene_info = lambda i: deepcopy(scene)

    def run(self, env, jobs, bundle):
        args = self.args
        agents = []
        recorded = {}
        for i, (_, name, _) in enumerate(jobs):
            if name.startswith("recorded_"):
                recorded[i] = recorded_commands(
                    args.models / name.removeprefix("recorded_"),
                    args.task,
                    self.demo,
                    self.actions,
                    self.q,
                )
                agents.append(None)
                continue
            model = bundle
            if name not in ("expert", "delta", "trained", "native"):
                model = Bundle(args.models / name, "cuda:0")
                if model.info["fit_demo"] != [args.task, self.demo]:
                    raise ValueError("Mismatched overfit checkpoint")
            agents.append(
                None if name in ("expert", "delta") else Policy(model, seed=0)
            )
        low, high = (getattr(bundle.net, k).cpu().numpy() for k in ("low", "high"))
        traces = [dict(rgb=[], q=[], action=[], events=[]) for _ in jobs]
        cmds = {}
        t = 0
        while not env.is_episode_end():
            active = env.get_running_env_idx_list()
            if not active:
                break
            if t % 50 == 0:
                print("fitcheck", t, list(env.success), flush=True)
            if t % bundle.period == 0 or any(
                jobs[i][1] == "expert" and t < len(self.q) for i in active
            ):
                env.obs_manager.render_for_capture()
                obs = env.obs_manager.get_obs(env_idx_list=active)
                for i in active:
                    if t % bundle.period and jobs[i][1] != "expert":
                        continue
                    rgb, q, sentence = observation(obs[i])
                    trace = traces[i]
                    trace["rgb"].append(rgb)
                    trace["q"].append(q)
                    trace["native"] = sentence
                    if jobs[i][1] == "delta":
                        # Oracle, never a model result. Even with perfect demonstration
                        # deltas, anchoring to measured q can accumulate tracking lag.
                        ts = np.minimum(t + np.arange(bundle.period), len(self.q) - 1)
                        anchor = self.q[t] if t < len(self.q) else self.actions[-1]
                        cmds[i] = np.clip(q + (self.actions[ts] - anchor), low, high)
                    if agents[i] is not None:
                        text = sentence if jobs[i][1] == "native" else self.sentence
                        cmds[i], event = agents[i].propose(rgb, q, text)
                        trace["events"].append(event)
            executed = []
            for i in active:
                if jobs[i][1] == "expert" or i in recorded:
                    stream = self.actions if i not in recorded else recorded[i][0]
                    a = stream[min(t, len(stream) - 1)]
                else:
                    a = cmds[i][t % bundle.period]
                traces[i]["action"].append(a)
                executed.append(joint_action(a))
            env.take_action_batch(executed, active)
            t += 1
        if env.unstable_envs:
            raise RuntimeError(f"Unstable simulation {env.unstable_envs}")
        success = [
            bool(a and b) for a, b in zip(env.end_flag, env.success, strict=True)
        ]
        scores = env.reward_manager.get_score(reward_lst=list(map(float, success)))
        for i, job in enumerate(jobs):
            count = int(env.take_action_cnt[i])
            if count <= 0 or (not env.end_flag[i] and count < env.step_lim):
                raise RuntimeError("Truncated native episode")
            trace = traces[i]
            path = location(args, job)
            path.parent.mkdir(exist_ok=True, parents=True)
            np.savez(
                path.with_suffix(".npz"),
                **{k: trace[k] for k in ("rgb", "q", "action")},
            )
            diff = np.abs(trace["rgb"][0].astype(float) - self.initial)
            result = dict(
                source_demo=self.demo,
                demo_length=len(self.q),
                steps=count,
                success=success[i],
                score=100.0 if success[i] else float(scores[i]),
                initial_rgb_mae=diff.mean((1, 2, 3)).tolist(),
                initial_q_max=float(np.max(np.abs(trace["q"][0] - self.q[0]))),
                queries=[
                    [int(q[1]), int(q[2])] for q in env.reward_manager.query_list[i]
                ],
                checkpoint=agents[i].bundle.info["weights_sha256"]
                if agents[i]
                else recorded[i][1]
                if i in recorded
                else None,
                instruction=agents[i].sentence
                if agents[i]
                else self.sentence
                if i in recorded
                else None,
                native=trace["native"],
                events=trace["events"],
            )
            print(job, {k: v for k, v in result.items() if k != "events"}, flush=True)
            write(args, job, result)
