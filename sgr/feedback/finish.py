"""Autonomous completion with one bounded opportunity to resume or retry a stalled action."""

import gc
import time
from pathlib import Path

import numpy as np

from ..large.replay import video
from ..robotwin.scene import save, sha
from . import RELEASE, manifest_hash
from .completion import WINDOW, Completion, choose, stalled
from .native import Native, arguments, parameters, play, schedule, starts
from .scenes import location, read, reopen_native

SOURCES = {"full": "calibrated", "retry": "release"}


class Finish:
    """No access to the task identifier, judge, time limit, seed or measured contacts."""

    def __init__(self, request, mode, bank, cfg, bias):
        if mode not in SOURCES:
            raise ValueError("Unknown completion mode")
        # The retry-only ablation computes the identical image features for routing.
        # A support cap of zero disables the initial correction on every input.
        gate = cfg if mode == "full" else dict(cfg, max_support=0.0)
        self.controller = Native(request, "calibrated", gate, bias)
        self.images = self.controller.images
        self.bank = bank
        self.history = []
        self.repair = None

    def __call__(self, x):
        if isinstance(x, str):
            return self.controller(x)
        u, event = self.controller(x)
        t = event["step"]
        if t != 8 * len(self.history):
            raise ValueError("Inconsistent step schedule")
        if not t:
            self.skill = self.controller.anchor["inferred"]
            self.after = self.bank.due[self.skill]
            event.update(
                after=self.after,
                inferred=self.skill,
                support=self.controller.anchor["support"],
            )
        if t >= self.after and t % 24 == 0 and self.repair is None:
            then = time.monotonic()
            prior = np.concatenate(self.history)
            if stalled(prior, self.after) == t:
                self.at = t
                self.kind, self.repair = choose(
                    self.bank, self.skill, prior, self.controller.bias
                )
                event.update(
                    retry=True, plan=sha(self.repair.tobytes()), triggered_at=t
                )
            event["latency_ms"] += 1000 * (time.monotonic() - then)
        if self.repair is not None:
            i = t - self.at
            if i < WINDOW:
                event.update(repair=self.kind, index=i // 8)
                u = self.repair[i : i + 8]
        self.history.append(u.copy())
        return u, event


def forks(sources, bank):
    """Only run forks that can diverge. Reading prefix length mimics the native stop rule."""
    a = sources["calibrated"]
    ref = sources["release"]
    deadline = bank.due[a["anchor"]["inferred"]]
    plan = {}
    for mode, tag in SOURCES.items():
        r = sources[tag]
        u = r["u"]
        at = stalled(u, deadline)
        if at is None or len(u) == at:
            plan[mode] = (tag, None)
        elif mode == "retry" and not a["applied"]:
            if ref["commands"] != a["commands"] or plan["full"] != ("full", at):
                raise ValueError("Incompatible shared branch")
            plan[mode] = ("full", at)
        else:
            plan[mode] = (mode, at)
    return plan


def original(folder, stem):
    sources = {}
    for tag in SOURCES.values():
        path = folder / "eval" / tag / stem
        row = read(path.with_suffix(".json"))
        u = np.load(path.with_suffix(".npy"))
        if (
            row["tag"] != tag
            or row["weights"] != RELEASE
            or row["opening"] != "direct"
            or sha(u.tobytes()) != row["commands"]
            or row["steps"] != len(u)
        ):
            raise ValueError("Invalid source trajectory")
        sources[tag] = dict(row, u=u)
    return sources


def run_trial(
    root,
    source,
    job,
    tag,
    robot,
    request,
    bank,
    cfg,
    bias,
    protocol,
    prior,
    at,
    reference,
):
    stem = f"{job['task']}-{job['start']}"
    out = root / "eval" / tag / stem
    if out.with_suffix(".json").exists():
        if read(out.with_suffix(".json"))["signature"] != protocol:
            raise ValueError("Changed policy")
        return robot
    agent = Finish(request, tag, bank, cfg, bias)
    env, scene = reopen_native(location(source, job), robot)
    try:
        if any(scene[k] != v for k, v in job.items()) or any(
            scene[k] != prior[k]
            for k in ("initial", "rgb", "seed", "instruction", "limit")
        ):
            raise ValueError("Changed native conditions")
        row, data, frames = play(env, scene, agent)
        u = data.pop("commands")
        if (
            row["weights"] != RELEASE
            or row["interventions"] != 1
            or agent.at != at
            or not np.array_equal(u[:at], prior["u"][:at])
            or agent.controller.applied != prior["applied"]
        ):
            raise ValueError("Controller failed to reproduce the preceding trajectory")
        with np.load(reference) as old:
            for k, n in [("q", at // 8 + 1), ("aperture", at // 8 + 1), ("dz", at)]:
                if not np.array_equal(old[k][:n], data[k][:n]):
                    raise ValueError("Unmatched prefix physics")
        row.update(
            tag=tag,
            opening="direct",
            signature=protocol,
            applied=agent.controller.applied,
            anchor=agent.controller.anchor,
            at=at,
            repair=agent.kind,
        )
        np.save(out.with_suffix(".npy"), u)
        np.savez(
            out.with_suffix(".npz"),
            **data,
            repair=agent.repair,
            first=agent.controller.first,
            proposal=agent.controller.proposal,
        )
        video(out.with_suffix(".mp4"), np.stack(frames), 6.25)
        save(out.with_suffix(".json"), row)
        print(
            "Finish",
            tag,
            stem,
            agent.kind,
            at,
            row["steps"],
            row["success"],
            flush=True,
        )
        return env.robot
    finally:
        env.close_env(clear_cache=True)
        del env
        gc.collect()


def main():
    p = arguments(__doc__, "runs/completion", __spec__.name)
    p.add_argument(
        "--prepare",
        action="store_true",
        help="Index only physically distinct forks before starting the GPU workers",
    )
    args = p.parse_args()
    root = args.root.resolve()
    from .deployment import manifest

    if manifest(Path.cwd()) != read(root / "policy.json"):
        raise ValueError("Rerun the locked policy with the recorded weights")
    raw = Path("runs/native").resolve()
    jobs = starts(read(Path("cache/rt50/index.json"))["tasks"])
    cfg, bias = parameters(Path("runs/centering"))
    protocol = manifest_hash(read(root / "policy.json"))
    for k in SOURCES:
        (root / "eval" / k).mkdir(exist_ok=True, parents=True)
    bank = Completion()
    routing = root / "routes.json"
    if args.prepare:
        routes = {}
        for _, job in jobs:
            stem = f"{job['task']}-{job['start']}"
            decisions = forks(original(raw, stem), bank)
            routes[stem] = {k: at for k, (file, at) in decisions.items() if file == k}
        save(routing, {"protocol": protocol, "records": routes})
        print("Distinct recovery rollouts", sum(map(len, routes.values())), flush=True)
        return
    selection = read(routing)
    if selection["protocol"] != protocol or len(selection["records"]) != len(jobs):
        raise ValueError("Rebuild the list of distinct forks")
    jobs = [
        (source, job)
        for source, job in jobs
        if selection["records"][f"{job['task']}-{job['start']}"]
    ]

    def run(source, job, robot, request):
        stem = f"{job['task']}-{job['start']}"
        cases = original(raw, stem)
        for tag, (file, at) in forks(cases, bank).items():
            if file != tag:
                continue
            orig = SOURCES[tag]
            robot = run_trial(
                root,
                source,
                job,
                tag,
                robot,
                request,
                bank,
                cfg,
                bias,
                protocol,
                cases[orig],
                at,
                raw / "eval" / orig / (stem + ".npz"),
            )
        return robot

    if args.client is None and all(
        (root / "eval" / tag / (stem + ".json")).is_file()
        for stem, tags in selection["records"].items()
        for tag in tags
    ):
        # Reuse the ordinary signature checks without loading the WAM on each GPU.
        for source, job in jobs:
            run(source, job, None, None)
        print(f"Recovered {len(jobs)} starts from disk. Run finish for a full audit.")
        return

    schedule(args, root, jobs, run)


if __name__ == "__main__":
    main()
