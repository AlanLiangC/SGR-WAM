"""Test recovery on complete native episodes with no external faults or scene resets."""

import argparse
import fcntl
import gc
import time
from itertools import pairwise
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

from ..large.replay import video
from ..robotwin.scene import save, sha
from ..robotwin.simulator import init
from . import RELEASE, manifest_hash
from .evaluate import group, rollout
from .kinematics import separation
from .scenes import read, reopen
from .support import Support

SETTINGS = {"quantile": 0.8, "multiple": 1.5, "gap": 0.06, "margin": 0.4}
DEV_MODES = ("align", "return", "reach")
EARLY_MODES = ("short", "guide")
APPROACH = {"initial": 0.05, "proposed": 0.085, "open": 0.8}


def forecast(a, proposal, started, chunk):
    """Only compare goals before first contact and after an agreed approach."""
    if (
        a["confidence"] < SETTINGS["margin"]
        or started.shape != (24, 14)
        or chunk.shape != (24, 14)
        or started[:, 6::7].min() < APPROACH["open"]
    ):
        return None
    return {
        "initial": separation(started[-1], proposal[23]),
        "proposed": separation(chunk[-1], proposal[47]),
    }


def conflict(info):
    return bool(
        info
        and info["initial"] < APPROACH["initial"]
        and info["proposed"] > APPROACH["proposed"]
    )


def guide(proposal, q, steps):
    if steps not in (24, 72):
        raise ValueError("Expected 24 or 72 commands")
    residual = q - proposal[23]
    rot = np.arange(14) % 7 != 6
    offset = residual.copy()
    offset[rot] = np.round(residual[rot] / (2 * np.pi)) * (2 * np.pi)
    offset[~rot] = 0
    taper = np.maximum(0, 1 - np.arange(1, steps + 1, dtype=np.float32) / 24)
    return proposal[24 : 24 + steps] + offset + taper[:, None] * (residual - offset)


def horizon(meta):
    lengths = {k: [] for k in meta["tasks"]}
    for e in meta["episodes"]:
        if e["id"] % 20 != 19:
            lengths[e["task"]].append(e["frames"])
    return {
        k: 24
        * int(
            np.ceil(
                np.quantile(values, SETTINGS["quantile"]) * SETTINGS["multiple"] / 24
            )
        )
        for k, values in lengths.items()
    }


def reference(stem):
    for parent in (
        "runs/generalization/eval/release/clean/normal",
        "runs/generation/eval/release",
    ):
        src = Path(parent) / (stem + ".json")
        if src.exists():
            return src
    for tag in ("rank", "other"):
        src = Path("runs/branch/eval") / tag / (stem + ".json")
        if src.exists() and read(src)["events"][3]["route"] == "release":
            return src
    raise FileNotFoundError(stem)


def displaced(anchor, cmd, support):
    if len(cmd) != 24 or anchor["confidence"] < SETTINGS["margin"]:
        return None
    return support.evidence(anchor["inferred"], cmd)


def due(evidence):
    return evidence is not None and evidence["gap"] >= SETTINGS["gap"]


def prepare(root):
    items = []
    support = Support()
    clock = horizon(read(Path("cache/rt50/index.json")))
    for f in sorted((root / "dev_anchor").glob("*.json")):
        a = read(f)
        orig = reference(f.stem)
        cmd = np.load(orig.with_suffix(".npy"))
        if a["rgb"] != read(orig)["rgb"]:
            raise ValueError("Changed scene")
        evidence = displaced(a, cmd[48:72], support)
        _, proposal = load_anchor(root, f.stem, True)
        prediction = forecast(a, proposal, cmd[:24], cmd[24:48])
        limit = clock[a["inferred"]]
        items.append(
            {
                "stem": f.stem,
                "ref": str(orig),
                "delay": limit,
                "evidence": evidence,
                "early": due(evidence),
                "late": len(cmd) > limit,
                "prediction": prediction,
                "anticipated": conflict(prediction),
            }
        )
    if len(items) != 500:
        raise ValueError("Incomplete previous trajectories")
    save(root / "development.json", items)
    for key in ("early", "late", "anticipated"):
        cases = [r for r in items if r[key]]
        print(
            key,
            len(cases),
            sum(read(Path(r["ref"]))["success"] for r in cases),
            "past successes",
        )
        print(*[r["stem"] for r in cases])


def interpolate(a, b, n):
    return np.linspace(a, b, n + 1, dtype=np.float32)[1:]


def align(proposal, q):
    """Move to the predicted approach before executing the predicted contact segment."""
    rot = np.arange(14) % 7 != 6
    path = proposal[47:].copy()
    delta = path[0] - q
    delta[rot] = (delta[rot] + np.pi) % (2 * np.pi) - np.pi
    path += q + delta - path[0]
    return np.vstack([interpolate(q, path[0], 24), path[1:]])


def retreat(history, home):
    """Physically retrace to the approach of the most recent grasp with open jaws."""
    raw = np.vstack([home, history])
    opening = raw[:, 6::7] > 0.65
    edges = np.flatnonzero((~opening[1:] & opening[:-1]).any(1))
    target = max(0, int(edges[-1]) - 30) if len(edges) else 0
    u = raw[target:][::-1].copy()
    start = u[0].copy()
    u[:, 6::7] = 1.0
    rot = np.arange(14) % 7 != 6
    # Compress repetitive segments without forcing a jump on either arm.
    weight = np.maximum(0.0, np.abs(np.diff(u[:, rot], axis=0)).max(1) - 0.01)
    arc = np.cumsum(np.r_[0.0, weight + 1.0e-5])
    ticks = np.linspace(0, arc[-1], 61)[1:]
    back = np.column_stack([np.interp(ticks, arc, col) for col in u.T]).astype(
        np.float32
    )
    return np.vstack((interpolate(start, u[0], 12), back))


def reach(history, home):
    """Make a small correction along the most recent approach, retaining both jaws."""
    q = history[-1]
    path = np.vstack([home, history])
    diff = q - path
    diff[:, 6::7] = 0
    move = np.abs(diff).max(1)
    ids = np.flatnonzero(move > 0.13)
    d = diff[ids[-1]] if len(ids) else diff[0]
    d = d / max(float(np.max(np.abs(d))), 0.1)
    arc = np.array([0, 0.07, -0.05, 0.13, -0.09, 0.18, 0], np.float32)
    points = q + arc[:, None] * d
    return np.vstack([interpolate(a, b, 12) for a, b in pairwise(points)])


def load_anchor(root, stem, dev):
    p = root / ("dev_anchor" if dev else "anchor") / stem
    row = read(p.with_suffix(".json"))
    u = np.load(p.with_suffix(".npy"))
    if (
        sha(u.tobytes()) != row["proposal"]
        or u.shape != (96, 14)
        or not np.isfinite(u).all()
    ):
        raise ValueError("Broken first-frame prediction")
    return row, u


class Controller:
    """One correction per episode. History contains only commands already executed."""

    def __init__(
        self, request, anchor, proposal, deadline, support, early, late, prefix=None
    ):
        self.request = request
        self.anchor = anchor
        self.proposal = proposal
        self.limit = deadline
        self.support = support
        self.early = early
        self.late = late
        self.prefix = prefix
        self.history = []
        self.pending = None
        self.changed = False
        self.saved = None

    def __call__(self, x):
        if isinstance(x, str):
            if self.anchor["caption"] != sha(x.encode()):
                raise ValueError("Wrong task instruction")
            return self.request(x)
        rgb, q = x
        n = len(self.history) * 8
        event = {
            "step": n,
            "proposed": False,
            "retry": False,
            "euler_steps": 0,
            "latency_ms": 0.0,
        }
        if n == 0:
            self.home = q.copy()
            if self.anchor["q"] != sha(q.tobytes()) or self.anchor["rgb"] != sha(
                rgb.tobytes()
            ):
                raise ValueError(
                    "The cached anchor must only see the actual initial observation"
                )
            event.update(
                inferred=self.anchor["inferred"],
                confidence=self.anchor["confidence"],
                deadline=self.limit,
                signature=self.anchor["signature"],
                proposal=self.anchor["proposal"],
            )
        if n % 24 == 0:
            started = time.monotonic()
            event["input_rgb"] = sha(rgb.tobytes())
            if self.prefix is not None and n < len(self.prefix):
                cmd = self.prefix[n : n + 24]
                event["replayed"] = True
            elif self.pending is not None and len(self.pending):
                cmd, self.pending = self.pending[:24], self.pending[24:]
                event["recovery"] = True
            else:
                cmd = self.request({"candidates": 1, "rgb": rgb, "q": q, "step": n})[0]
                event.update(
                    proposed=True, euler_steps=10, candidate=sha(cmd.tobytes())
                )
                trigger = None
                if n == 24:
                    self.first = cmd.copy()
                    result = forecast(
                        self.anchor, self.proposal, np.concatenate(self.history), cmd
                    )
                    event["prediction"] = result
                    if self.early in EARLY_MODES and conflict(result):
                        trigger = self.early
                if n == 48:
                    self.saved = cmd.copy()
                    info = displaced(self.anchor, cmd, self.support)
                    event["evidence"] = info
                    if self.early == "align" and due(info):
                        trigger = "align"
                if n == self.limit and not self.changed and self.late:
                    trigger = self.late
                if trigger:
                    if self.changed:
                        raise ValueError("Only one intervention allowed")
                    if trigger in EARLY_MODES:
                        path = guide(self.proposal, q, 24 if trigger == "short" else 72)
                    elif trigger == "align":
                        path = align(self.proposal, q)
                    else:
                        action = {"return": retreat, "reach": reach}[trigger]
                        path = action(np.concatenate(self.history), self.home)
                    self.changed = True
                    event.update(retry=True, mode=trigger, plan=sha(path.tobytes()))
                    cmd, self.pending = path[:24], path[24:]
            if cmd.shape != (24, 14) or not np.isfinite(cmd).all():
                raise ValueError("Unexpected segment")
            self.chunk = cmd
            event["latency_ms"] = 1000 * (time.monotonic() - started)
        k = n % 24
        action = self.chunk[k : k + 8]
        self.history.append(action)
        return action, event


def episode(root, job, tag, robot, request, support, clock, dev, policy, base):
    stem = job["stem"]
    out = root / ("dev" if dev else "eval") / tag / stem
    out.parent.mkdir(exist_ok=True, parents=True)
    if out.with_suffix(".json").exists():
        return robot
    with (root / "leases" / (tag + "-" + stem)).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return robot
        if out.with_suffix(".json").exists():
            return robot
        a, proposal = load_anchor(root, stem, dev)
        limit = clock[a["inferred"]]
        prefix = None
        if dev:
            log = Path(job["ref"])
            initial = 24 if tag in EARLY_MODES else 48 if tag == "align" else limit
            prefix = np.load(log.with_suffix(".npy"))[:initial].copy()
            early, late = (tag, None) if tag in ("align", *EARLY_MODES) else (None, tag)
        else:
            early, late = None, None
        ctrl = Controller(request, a, proposal, limit, support, early, late, prefix)
        env, scene = reopen(base / a["scene"], robot)
        try:
            row, data, frames = rollout(env, scene, ctrl, "normal")
            if row["weights"] != RELEASE or bool(row["interventions"]) != (
                tag != "release"
            ):
                raise ValueError(f"Wrong policy or decision {tag} {stem}")
            u = data.pop("commands")
            if dev:
                if not np.array_equal(u[:initial], prefix):
                    raise ValueError("Different pre-intervention sequence")
                with np.load(log.with_suffix(".npz")) as f:
                    for key, stop in (("q", initial // 8 + 1), ("dz", initial)):
                        if not np.array_equal(f[key][:stop], data[key][:stop]):
                            raise ValueError(f"Changed physics at {stem} ({key})")
            row.update(
                tag=tag, settings=manifest_hash(SETTINGS), policy=manifest_hash(policy)
            )
            np.save(out.with_suffix(".npy"), u)
            np.savez(
                out.with_suffix(".npz"),
                **data,
                proposed=ctrl.saved if ctrl.saved is not None else np.empty(0),
                first=getattr(ctrl, "first", np.empty(0)),
            )
            if not dev:
                video(out.with_suffix(".mp4"), np.stack(frames), 6.25)
            save(out.with_suffix(".json"), row)
            print("Episode", tag, stem, row["success"], row["steps"], flush=True)
            return env.robot
        finally:
            env.close_env(clear_cache=True)
            del env
            gc.collect()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/field"))
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--client", type=int)
    p.add_argument("--lanes", type=int, default=4)
    p.add_argument(
        "--stage", choices=("plan", "develop", "release", "confirm"), required=True
    )
    p.add_argument(
        "--include-development",
        action="store_true",
        help="Use the same frozen WAM workers for additional development forks before baseline episodes",
    )
    p.add_argument(
        "--modes",
        nargs="+",
        choices=DEV_MODES + EARLY_MODES,
        default=list(DEV_MODES + EARLY_MODES),
    )
    p.set_defaults(model=None)
    args = p.parse_args()
    root = args.root.resolve()
    if args.stage == "plan":
        return prepare(root)
    if args.client is None:
        return group(args, client_module=__spec__.name)
    support = Support()
    clock = horizon(read(Path("cache/rt50/index.json")))
    dev = args.stage == "develop"
    if dev or args.include_development:
        cases = [
            (job, mode)
            for job in read(root / "development.json")
            for mode in args.modes
            if job[
                "anticipated"
                if mode in EARLY_MODES
                else "early"
                if mode == "align"
                else "late"
            ]
        ]
    if dev:
        policy = {"stage": "develop"}
        trials = cases
    elif args.stage == "release":
        policy = {"stage": "release"}
        trials = [
            ({"stem": p.stem}, "release")
            for p in sorted((root / "anchor").glob("*.json"))
        ]
        if len(trials) != 200:
            raise ValueError("Incomplete evaluation anchors")
        if args.include_development:
            trials = cases + trials
    elif args.stage == "confirm":
        from .branch import cohort
        from .generation import episode as generation

        policy = {}
        jobs = cohort(support.tasks, 1300000)
        manifest = read(root / "confirmation.json")["records"]
        trials = []
        for job in jobs:
            key = f"{job['task']}-{job['start']}"
            for tag in ("matched", "spatial"):
                cmd = np.load(root / "prefix" / tag / (key + ".npy"))
                if sha(cmd.tobytes()) != manifest[key][tag]:
                    raise ValueError("Different frozen prefix")
                trials.append((job, tag))
    for job, tag in trials:
        if "ref" in job:
            job["ref"] = str(Path(job["ref"]).resolve())
    base = Path.cwd()
    (root / "leases").mkdir(exist_ok=True, parents=True)
    init()
    robot = None
    with Connection(args.client) as channel:

        def request(msg):
            channel.send(msg)
            if not channel.poll(480):
                raise TimeoutError("Action service timed out")
            return channel.recv()

        for subset in (trials[args.shard :: args.world], trials):
            for job, tag in subset:
                if args.stage == "confirm":
                    robot = generation(root, job, tag, robot, request)
                    continue
                old = "ref" in job
                settings = {"stage": "develop"} if old else policy
                robot = episode(
                    root, job, tag, robot, request, support, clock, old, settings, base
                )
        channel.send(None)


if __name__ == "__main__":
    main()
