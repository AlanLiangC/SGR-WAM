"""Single scene and environment slot throughout collection, training and control."""

import hashlib
import json
import time

import numpy as np
import torch

from ..observations import joint_action, observation
from ..policy import Bundle, Policy
from .fitcheck import FitBatch
from .main import write


def array(x):
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    return np.asarray(x).copy()


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def sense(env):
    env.obs_manager.render_for_capture()
    obs = env.obs_manager.get_obs(env_idx_list=[0])[0]
    rgb, q, _ = observation(obs)
    return rgb.copy(), q.copy()


def props(env):
    lm = env.scene_manager.layout_manager
    for kind in ("Rigid", "Articulation", "Geometry"):
        for rec in lm.get_layout_records(0, kind):
            key = rec["inst_name"]
            yield key, kind, lm.get_scene_object(0, key)


ARTICULATION_FIELDS = (
    "root_transforms",
    "root_velocities",
    "dof_positions",
    "dof_velocities",
    "dof_position_targets",
    "dof_velocity_targets",
)


def prop_view(kind, obj):
    if kind == "Articulation":
        return obj._articulation_view._physics_view, ARTICULATION_FIELDS
    return obj._rigid_prim_view._physics_view, ("transforms", "velocities")


def physical(env):
    data = {}
    for i, actor in enumerate(env.robot_manager.robot_key):
        v = actor.root_physx_view
        for k in ARTICULATION_FIELDS:
            data[f"arm{i}/{k}"] = array(getattr(v, "get_" + k)())
    for key, kind, obj in props(env):
        if kind == "Geometry":
            data[key + "/pose"] = array(obj.get_state()["root_pose"])
            continue
        view, names = prop_view(kind, obj)
        for k in names:
            data[key + "/" + k] = array(getattr(view, "get_" + k)())
    cam = env.camera_manager
    for i, name in enumerate(cam.camera_names[0]):
        data[name + "/K"] = array(cam.get_camera_intrinsics(i, 0))
        data[name + "/T"] = array(cam.get_camera_extrinsics(i, 0))
    return data


def write_state(env, saved):
    manager = env.robot_manager
    manager.control_manager.reset()
    for i, actor in enumerate(manager.robot_key):
        actor.reset()

        def get(k):
            return torch.as_tensor(saved[f"arm{i}/{k}"], device=actor.device)

        actor.write_joint_state_to_sim(get("dof_positions"), get("dof_velocities"))
        actor.set_joint_position_target(get("dof_position_targets"))
        actor.set_joint_velocity_target(get("dof_velocity_targets"))
        actor.write_data_to_sim()
    for key, kind, obj in props(env):
        if kind == "Geometry":
            continue
        v, names = prop_view(kind, obj)
        for k in names:
            ref = getattr(v, "get_" + k)()
            value = saved[key + "/" + k].copy()
            idx = np.array([0], dtype=np.int32)
            if torch.is_tensor(ref):
                value = torch.as_tensor(value, device=ref.device)
                idx = torch.as_tensor(idx, device=ref.device)
            getattr(v, "set_" + k)(value, idx)


def restore(env, saved):
    # With Fabric off, forward() alone leaves USD at the previous camera poses.
    # Flush the state once outside the episode, then write the exact state again.
    write_state(env, saved)
    env.sim_step(render=True)
    write_state(env, saved)
    env.sim.sim.physics_sim_view.update_articulations_kinematic()
    env.sim.sim.forward()
    env.success, env.end_flag, env.take_action_cnt = [True], [False], [0]
    env.robot_manager.set_robot_init_state()
    if env.contact_monitor is not None:
        env.contact_monitor.clear_buffers()
    env.reward_manager.reset()
    env.reward_manager.init_state()
    env.run_reward()
    if hasattr(env, "get_score"):
        env.get_score()
    for _ in range(20):
        env.render()
    rgb, q = sense(env)
    return physical(env), rgb, q


def assert_identical(expected, actual):
    if set(expected) != set(actual):
        raise ValueError("Missing or additional state fields")
    errors = {}
    for k, x in expected.items():
        y = actual[k]
        if (
            x.shape != y.shape
            or x.dtype != y.dtype
            or not np.isfinite(y).all()
            or not np.array_equal(x, y)
        ):
            errors[k] = (x.tolist(), y.tolist())
    if errors:
        raise RuntimeError(f"Initial state mismatch: {errors}")


def reset_branch(env, root, name, start, state, rgb, q):
    current, fresh, joints = restore(env, start)
    first = rgb.copy() if name == "snapshot" else fresh
    np.savez(root / f"{name}_initial.npz", rgb=first, fresh=fresh, q=joints, **current)
    assert_identical({**state, "q": q}, {**current, "q": joints})
    if env.take_action_cnt != [0] or env.end_flag != [False] or env.unstable_envs:
        raise RuntimeError("Dirty episode boundary")
    result = dict(
        fields_equal=len(current),
        q_equal=True,
        rgb_equal=np.array_equal(rgb, first),
        rgb_sha256=digest(first),
        q_sha256=digest(joints),
        rerender_mae=np.abs(fresh.astype(float) - rgb).mean((1, 2, 3)).tolist(),
        rerender_sha256=digest(fresh),
    )
    print("Matched reset", name, result, flush=True)
    return first, joints, result


def branch(env, root, name, bundle, sentence, first, q, check, playback=None):
    # snapshot: the captured sensor reading at the common branch point.
    # fresh: render the same physics state again before the very first command.
    policy = Policy(bundle, seed=0) if playback is None else None
    frames, positions, actions, events = [], [], [], []
    period = bundle.period
    while not env.is_episode_end():
        t = len(actions)
        # Match the renderer cadence used for training, also between decisions.
        rgb, joints = (first, q) if t == 0 else sense(env)
        if policy is None:
            a = playback[min(t, len(playback) - 1)]
        else:
            if t % period == 0:
                frames.append(rgb)
                positions.append(joints)
                cmd, event = policy.propose(rgb, joints, sentence)
                events.append(event)
            a = cmd[t % period]
        actions.append(a.copy())
        env.take_action_batch([joint_action(a)], [0])
    if (
        env.unstable_envs
        or not env.end_flag[0]
        or int(env.take_action_cnt[0]) != len(actions)
    ):
        raise RuntimeError("Invalid simulation episode")
    np.savez(root / f"{name}.npz", rgb=frames, q=positions, action=actions)
    success = bool(env.success[0])
    scores = env.reward_manager.get_score(reward_lst=[float(success)])
    result = dict(
        initial=check,
        steps=len(actions),
        success=success,
        score=100.0 if success else float(scores[0]),
        decisions=len(events),
        advances=[r["step"] for r in events if r["advanced"]],
        queries=[[int(r[1]), int(r[2])] for r in env.reward_manager.query_list[0]],
    )
    # Compute differences after termination. No teacher signals in the control loop.
    with np.load(root / "expert.npz", allow_pickle=False) as z:
        if policy is not None and len(frames) > 1:
            result["next_rgb_mae"] = float(
                np.abs(frames[1].astype(float) - z["rgb"][period]).mean()
            )
            result["next_joint_max"] = float(
                np.max(np.abs(positions[1] - z["q"][period]))
            )
    print("Episode", name, result, flush=True)
    (root / f"{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def evaluate(env, args, start, state, rgb, q, sentence, demo):
    root = args.out / args.task
    torch.set_float32_matmul_precision("high")
    bundle = Bundle(args.models, "cuda:0")
    info = json.loads((args.models / "check.json").read_text())
    trace_hash = hashlib.sha256((root / "expert.npz").read_bytes()).hexdigest()
    if (
        info["trace_sha256"] != trace_hash
        or info["checkpoint"] != bundle.info["weights_sha256"]
        or bundle.info["fit_demo"] != [args.task, demo]
        or not bundle.info["training"]["trace"]
    ):
        raise RuntimeError("Mismatched live training trace or checkpoint")
    with np.load(root / "expert.npz") as expert:
        assert_identical(
            {"rgb": rgb, "q": q}, {"rgb": expert["rgb"][0], "q": expert["q"][0]}
        )
    cases = {}
    for name in ("snapshot", "fresh", "playback"):
        initial = reset_branch(env, root, name, start, state, rgb, q)
        if name == "playback":
            with np.load(args.models / "after.npz") as z:
                stream = z["action"]
            cases[name] = branch(
                env, root, name, bundle, sentence, *initial, playback=stream
            )
        else:
            cases[name] = branch(env, root, name, bundle, sentence, *initial)
    return dict(
        source_demo=demo,
        checkpoint=info["checkpoint"],
        trace_sha256=trace_hash,
        instruction=sentence,
        teacher=info["after"],
        steps=info["options"]["steps"],
        cases=cases,
    )


class SnapshotBatch(FitBatch):
    def run(self, env, jobs, bundle):
        args = self.args
        root = args.out / args.task
        root.mkdir(parents=True, exist_ok=True)
        start = physical(env)
        print("Snapshot fields", list(start), flush=True)
        state, rgb, q = restore(env, start)
        print("Snapshot initial", digest(rgb), q, flush=True)
        np.savez(root / "initial.npz", rgb=rgb, q=q, **state)
        trace = []
        while not env.is_episode_end():
            t = len(trace)
            x, y = (rgb, q) if not t else sense(env)
            a = self.actions[min(t, len(self.actions) - 1)]
            trace.append((x, y, a))
            env.take_action_batch([joint_action(a)], [0])
        if (
            env.unstable_envs
            or not (env.end_flag[0] and env.success[0])
            or len(trace) > len(self.actions)
        ):
            raise RuntimeError(f"Expert failed: {env.success} {len(trace)}")
        x, y, a = map(np.stack, zip(*trace))
        np.savez(root / "expert.npz", rgb=x, q=y, action=a)
        # Reject a failed state restore before launching any optimization.
        pre_rgb, pre_q, _ = reset_branch(env, root, "preflight", start, state, rgb, q)
        control = [(pre_rgb, pre_q)]
        for command in a[:4]:
            env.take_action_batch([joint_action(command)], [0])
            control.append(sense(env))
        control_rgb, control_q = map(np.stack, zip(*control))
        np.savez(root / "control.npz", rgb=control_rgb, q=control_q, action=a[:4])
        assert_identical({"q": y[:5]}, {"q": control_q})
        print(
            "Control check",
            np.max(np.abs(control_q - y[:5])),
            np.abs(control_rgb.astype(float) - x[:5]).mean((2, 3, 4)),
            flush=True,
        )
        row = dict(
            mode="snapshot",
            variant="expert",
            task=args.task,
            source_demo=self.demo,
            instruction=self.sentence,
            success=True,
            steps=len(trace),
            rgb_sha256=digest(rgb),
            q_sha256=digest(q),
        )
        tmp = root / "expert.partial"
        tmp.write_text(json.dumps(row, indent=2))
        tmp.replace(root / "expert.json")
        print("Expert finished", row, flush=True)
        # Keep the same stage alive while the trainer on a different GPU fits this trace.
        for _ in range(1800):
            if (args.models / "check.json").is_file() and "after" in json.loads(
                (args.models / "check.json").read_text()
            ):
                break
            time.sleep(1)
        else:
            raise TimeoutError(args.models)

        result = evaluate(env, args, start, state, rgb, q, self.sentence, self.demo)
        write(args, jobs[0], result)
