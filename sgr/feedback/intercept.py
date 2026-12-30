"""Track movement near a predicted future gripper target before making contact."""

import argparse
import gc
from pathlib import Path

import cv2
import numpy as np

from ..robotwin.scene import heights, save, sha
from ..robotwin.simulator import init, observe
from .field import load_anchor
from .kinematics import hands
from .scenes import actuate, raw, read, reopen


def project(x):
    a, b, c = x
    depth = 0.6 * (a - 0.2) - 0.8 * (c - 1.35)
    scale = max(0.05, depth) * np.tan(np.deg2rad(37 / 2))
    return np.array(
        [
            0.5 + 0.375 * (0.032 - b) / scale,
            0.5 - 0.5 * (0.8 * (a - 0.2) + 0.6 * (c - 1.35)) / scale,
        ]
    )


def unproject(uv, height):
    u, v = uv
    half = np.tan(np.deg2rad(37 / 2))
    dx = (u - 0.5) * half / 0.375
    dy = (v - 0.5) * half / 0.5
    direction = np.array([0.6 - 0.8 * dy, -dx, -0.8 - 0.6 * dy])
    return np.array([0.2, 0.032, 1.35]) + direction * ((height - 1.35) / direction[2])


def motion(first, now, proposal):
    reaches = np.where(proposal[:, 6::7] < 0.25)
    if not len(reaches[0]) or reaches[0][0] < 32:
        return None
    at, arm = int(reaches[0][0]), int(reaches[1][0])
    pos = hands()(proposal[at])[arm]
    hw = np.array(first.shape[1::-1])
    point = project(pos) * hw
    radius = 0.16 * hw[0]
    mask = np.zeros(first.shape[:2], np.uint8)
    cv2.circle(mask, tuple(np.rint(point).astype(int)), int(radius), 255, -1)
    a, b = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (first, now)]
    xy = cv2.goodFeaturesToTrack(
        a, maxCorners=200, qualityLevel=0.004, minDistance=3, mask=mask
    )
    if xy is None or len(xy) < 8:
        return None
    opts = {"winSize": (15, 15), "maxLevel": 3}
    to, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, xy, None, **opts)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(b, a, to, None, **opts)
    valid = (
        (ok[:, 0] > 0)
        & (rev[:, 0] > 0)
        & (np.linalg.norm((xy - back)[:, 0], axis=-1) < 1.5)
    )
    if valid.sum() < 8:
        return None
    offsets = (to - xy)[valid, 0]
    median = np.median(offsets, axis=0)
    inliers = np.linalg.norm(offsets - median, axis=-1) < 3.0
    if inliers.sum() < max(8, 0.5 * len(offsets)):
        return None
    d = unproject((point + median) / hw, pos[2]) - pos
    if not 0.015 < np.linalg.norm(d) < 0.065:
        return None
    return {
        "shift": d.tolist(),
        "contact": at,
        "arm": arm,
        "inliers": int(inliers.sum()),
        "points": len(offsets),
    }


def intercept(proposal, info, scale, lift_steps=16):
    fk = hands()
    arm, at = info["arm"], info["contact"]
    d = scale * np.asarray(info["shift"])
    jaw = 6 + 7 * arm
    low = proposal[at].copy()
    low[jaw] = 1.0
    targets = [fk.translate(low, arm, d + [0, 0, 0.075]), fk.translate(low, arm, d)]
    pinch = targets[-1].copy()
    pinch[jaw] = 0.0
    targets.extend([pinch, pinch])
    high = fk.translate(pinch, arm, [0, 0, 0.10])
    targets.extend(np.linspace(pinch, high, lift_steps + 1, dtype=np.float32)[1:])
    return np.stack(targets)


def decide(first, now, proposal):
    """One decision at t=8. Abstain on weak motion or unreachable targets."""
    info = motion(first, now, proposal)
    action = None
    if info:
        for gain in (2.0, 1.75, 1.5):
            try:
                action = intercept(proposal, info, gain, lift_steps=12)
                info["gain"] = gain
                break
            except ValueError:
                pass
    return info, action


def screen(root, args):
    """Replay up to eight real actions, keeping only the two head images for audit."""
    import fcntl

    dev = args.screen == "development"
    output = root / ("dev_flow" if dev else "flow")
    output.mkdir(exist_ok=True)
    pairs = (
        [(r["stem"], Path(r["ref"]).resolve()) for r in read(root / "development.json")]
        if dev
        else [
            (f.stem, root / "eval/release" / f.name)
            for f in sorted((root / "anchor").glob("*.json"))
        ]
    )
    base = Path.cwd()
    init()
    robot = None
    for jobs in (pairs[args.shard :: args.world], pairs):
        for stem, path in jobs:
            f = output / stem
            if f.with_suffix(".json").exists() or not path.exists():
                continue
            with f.with_suffix(".lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if f.with_suffix(".json").exists():
                    continue
                a, u = load_anchor(root, stem, dev)
                cmd = np.load(path.with_suffix(".npy"))[:8]
                # A missing or early closure precludes this intervention at t=0.
                times = np.where(u[:, 6::7] < 0.25)[0]
                info = action = input_hash = None
                if len(times) and times[0] >= 32 and len(cmd) == 8:
                    env, ref = reopen(base / a["scene"], robot)
                    try:
                        rgb = raw(env)[0].copy()
                        if a["rgb"] != ref["rgb"] or a["caption"] != sha(
                            ref["instruction"].encode()
                        ):
                            raise ValueError("Wrong anchor")
                        h = heights(env)
                        heights_log = []
                        for x in cmd:
                            actuate(env, x)
                            heights_log.append(heights(env) - h)
                        with np.load(path.with_suffix(".npz")) as data:
                            if not np.array_equal(heights_log, data["dz"][:8]):
                                raise ValueError("Physics drift")
                        observe(env)
                        now = raw(env)[0]
                        input_hash = sha(now.tobytes())
                        info, action = decide(rgb, now, u)
                        np.savez(f.with_suffix(".npz"), first=rgb, now=now)
                        robot = env.robot
                    finally:
                        env.close_env(clear_cache=True)
                        del env
                        gc.collect()
                save(
                    f.with_suffix(".json"),
                    {
                        "stem": stem,
                        "info": info,
                        "rgb": a["rgb"],
                        "current": input_hash,
                        "prefix": sha(cmd.tobytes()),
                        "action": sha(action.tobytes()) if action is not None else None,
                    },
                )
                if info:
                    print("Motion", stem, info, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/field"))
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--screen", choices=("development", "confirm"))
    args = p.parse_args()
    root = args.root.resolve()
    if args.screen:
        cv2.setNumThreads(1)
        return screen(root, args)
    out = root / "motion"
    out.mkdir(exist_ok=True)
    items = [
        (r["stem"], Path(r["ref"]).resolve())
        for r in read(root / "development.json")
        if r["anticipated"]
    ]
    base = Path.cwd()
    init()
    robot = None
    for stem, path in items[args.shard :: args.world]:
        a, u = load_anchor(root, stem, True)
        scene = base / a["scene"]
        dest = out / (stem + ".json")
        if dest.exists():
            continue
        cmd = np.load(path.with_suffix(".npy"))[:8]
        results = []
        for scale in (0, 2, 3, 4, 5):
            env, _ref = reopen(scene, robot)
            try:
                rgb = raw(env)[0].copy()
                h = heights(env)
                for x in cmd:
                    actuate(env, x)
                observe(env)
                info = motion(rgb, raw(env)[0], u)
                if not info:
                    break
                try:
                    actions = intercept(u, info, scale)
                except ValueError:
                    results.append({"scale": scale, "ik": False})
                    continue
                result = []
                for x in actions:
                    if env.eval_success:
                        break
                    actuate(env, x)
                    result.append((heights(env) - h).tolist())
                results.append(
                    {
                        "scale": scale,
                        "ik": True,
                        "lift": result[-1],
                        "peak": np.max(result, axis=0).tolist(),
                        "success": bool(env.eval_success),
                    }
                )
                robot = env.robot
            finally:
                env.close_env(clear_cache=True)
                del env
                gc.collect()
        save(dest, {"stem": stem, "flow": info, "probes": results})
        print(
            "Probe",
            stem,
            info,
            [(r["scale"], r.get("lift")) for r in results],
            flush=True,
        )


if __name__ == "__main__":
    main()
