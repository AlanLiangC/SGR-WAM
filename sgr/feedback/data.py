"""Compile training-only contact forks. Keep independent calibration scenes by seed range."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from ..large.train import digest, write
from ..large.vision import compact, compose, load_encoder
from .contact import CLOSED, LOOKBACK
from .scenes import CONFIG, cohort, location, read


def fold(start):
    # Keep the fourth of each set of four new starts for calibration.
    if 1240000 <= start < 1250000:
        return "val" if start // 100 % 4 == 3 else "train"
    return "val" if start // 100 % 8 == 4 else "train"


def validate(row, job, scene, *, source="expert", plan=None):
    if (
        scene["split"] != "train"
        or scene["transfer"]
        or not scene["expert_success"]
        or row["task"] != job["task"]
        or row["seed"] != scene["seed"]
        or row["start"] != job["start"]
        or row["rgb"] != scene["rgb"]
        or row["source"] != source
        or row["plan"] != (scene["plan"] if source == "expert" else plan)
    ):
        raise ValueError("Training provenance mismatch")


def verified(trial):
    control = trial.get("continuation")
    return bool(
        trial["teacher"]
        and trial["initial"]
        and trial["success"]
        and trial["peak"] >= 0.01
        and trial["steps"] > 24
        and control
        and not control["success"]
        and control["steps"] > 0
    )


def outcomes(trial):
    """Rows are intact and missed states. Columns are continue and try again."""
    intact = trial["intact"]
    if (
        not trial["initial"]
        or not intact["initial"]
        or trial["initial"] == intact["initial"]
    ):
        raise ValueError("Missing or indistinguishable reset states")
    branches = (intact["nominal"], intact["alternative"], trial["continuation"], trial)
    if not all(
        arm
        and 0 < arm["steps"] <= trial["remaining"]
        and isinstance(arm["success"], bool)
        for arm in branches
    ):
        raise ValueError("Incomplete action comparisons")
    return np.array([a["success"] for a in branches], bool).reshape(2, 2)


def clean_block(u, t):
    return u[np.minimum(t + np.arange(8), len(u) - 1)]


@torch.inference_mode()
def visual(encoder, frames):
    x = torch.from_numpy(np.stack(frames)).to(device="cuda", dtype=torch.bfloat16)
    x = x.permute(0, 3, 1, 2)[:, :, None].contiguous() * (2 / 255) - 1
    z = encoder.model.encode(x, encoder.scale)[:, :, 0].contiguous()
    if not torch.isfinite(z).all():
        raise ValueError("Invalid visual features")
    return compact(z).cpu()


class Data:
    def __init__(self, encoder, choices=False, *, crossed=False):
        self.frames = []
        self.features = []
        self.encoder = encoder
        self.groups = {
            fold + "/" + k: []
            for fold in ("train", "val")
            for k in ("pair", "retry", "keep", "auto")
        }
        self.groups["val/tracks"] = []
        self.crossed = crossed
        if choices or crossed:
            self.groups["train/choice"] = []
            self.groups["val/choice"] = []
        self.tasks = read(CONFIG)["recovery_tasks"]
        self.size = 0

    def add(self, job, key, **fields):
        self.groups[fold(job["start"]) + "/" + key].append(
            dict(task=self.tasks.index(job["task"]), start=job["start"], **fields)
        )

    def image(self, img):
        idx = self.size
        self.size += 1
        self.frames.append(img)
        if len(self.frames) == 16:
            self.flush()
        return idx

    def flush(self):
        if self.frames:
            self.features.append(visual(self.encoder, self.frames))
            self.frames.clear()

    def expert(self, job, row, f, *, include_clean=True):
        if not row.get("native"):
            return
        q, a = f["clean_q"], f["commands"]
        clean_rgb = f["clean_rgb"]
        frames, all_frames = {}, []
        for i, joints in enumerate(q):
            held = include_clean and fold(job["start"]) == "val"
            if held:
                all_frames.append(self.image(clean_rgb[i]))
            if joints[6::7].min() < CLOSED:
                frames[8 * i] = all_frames[i] if held else self.image(clean_rgb[i])
                if include_clean:
                    self.add(
                        job, "keep", z=frames[8 * i], q=joints, u=clean_block(a, i * 8)
                    )
        # No clean or disturbed sample from these starts is optimized.
        for i, z in enumerate(all_frames):
            t = 8 * i
            self.add(
                job,
                "tracks",
                z=z,
                q=q[i],
                offset=i,
                valid=min(32, len(a) - t),
                u=a[np.minimum(t + np.arange(32), len(a) - 1)],
            )
        if row.get("rejection") or row.get("miss_continue", True):
            return
        interval = (
            row.get("offset")
            or row.get("early_close")
            or row.get("undershoot")
            or row["pulse"]
        )
        if row["normal_peak"] < 0.01 or interval[1] > row["first"]:
            raise ValueError("Invalid matched episode")
        ref = f["reference"]
        np.testing.assert_array_equal(ref, a[row["close"] - LOOKBACK])
        times = f["miss_time"].tolist()
        mis_q, mis_im = f["miss_q"], f["miss_rgb"]
        missing = {
            t: self.image(img)
            for t, img in zip(times, mis_im, strict=True)
            if t >= row["first"]
        }
        skip = {
            r["step"]
            for r in row["attempts"]
            if (r.get("continuation") or {}).get("success")
        }
        for label in row["labels"]:
            t = label["step"]
            if t < row["first"] or t in skip:
                continue
            if label["miss"] >= 0.01 or t not in frames or t not in missing:
                raise ValueError("Expected an empty grasp after the intervention")
            np.testing.assert_array_equal(q[t // 8], mis_q[times.index(t)])
            ready = t + 8 in frames and t + 8 in missing
            z = [frames[t], missing[t]]
            target = [frames[t + 8], missing[t + 8]] if ready else z
            self.add(
                job,
                "pair",
                z=z,
                target=target,
                has_next=ready,
                q=q[t // 8],
                u=clean_block(a, t),
                ref=ref,
                clear=label["normal"] >= 0.01,
            )
        for trial in row["attempts"]:
            if trial["teacher"] and not verified(trial):
                raise ValueError("Unverified retry")
            if (
                "train/choice" in self.groups
                and trial["step"] + 8 <= len(a)
                and (
                    ("intact" in trial and trial["step"] in frames)
                    if self.crossed
                    else (verified(trial) or not trial["success"])
                )
            ):
                from .harvest import propose

                t = trial["step"]
                current = mis_q[times.index(t)]
                alt = propose(current, ref, current[6::7] < CLOSED)
                if verified(trial):
                    np.testing.assert_array_equal(f[f"u_{t}"], alt)
                extra = {}
                if self.crossed:
                    np.testing.assert_array_equal(q[t // 8], current)
                    extra = {"intact": frames[t], "outcomes": outcomes(trial)}
                # Both counterfactual actions use one image and identical joints.
                # Only a measured failed control + successful reset supplies a rank.
                self.add(
                    job,
                    "choice",
                    z=missing[t],
                    q=current,
                    nominal=clean_block(a, t),
                    correction=alt[:8],
                    won=verified(trial),
                    **extra,
                )
            if not verified(trial):
                continue
            t = trial["step"]
            if t < row["first"] or t not in missing:
                raise ValueError("Correction before contact restoration")
            u = f[f"u_{t}"]
            seq = f[f"q_{t}"]
            np.testing.assert_array_equal(seq[0], mis_q[times.index(t)])
            np.testing.assert_array_equal(u[-1], ref)
            idx = [self.image(im) for im in f[f"rgb_{t}"]]
            for j in range(3):
                self.add(
                    job,
                    "retry",
                    z=idx[j],
                    target=idx[min(j + 1, 2)],
                    has_next=j < 2,
                    q=seq[j],
                    ref=ref,
                    stage=j,
                    origin=seq[0],
                    u=u[np.minimum(j * 8 + np.arange(24), 23)],
                )

    def autonomous(self, root, job, scene):
        # A real rollout can depart from the clean prefix. Never turn it into
        # a matched pair or an action teacher.
        base = root / "eval/release/train"
        stem = f"{job['task']}-{job['start']}"
        records, hashes = {}, []
        for branch in ("normal", "pulse"):
            p = base / branch / (stem + ".json")
            row = read(p)
            if (
                row["tag"] != "release"
                or row["branch"] != branch
                or any(
                    scene[k] != row[k]
                    for k in ("rgb", "initial", "seed", "instruction", "task")
                )
            ):
                raise ValueError("Changed autonomous control")
            hashes.extend([digest(p), digest(p.with_suffix(".npz"))])
            records[branch] = row
        if not records["normal"]["success"]:
            return hashes
        for branch, row in records.items():
            missed = branch == "pulse"
            if missed and (row["success"] or not row["pulse"][1]):
                continue
            stem_path = base / branch / stem
            a = np.load(stem_path.with_suffix(".npy"))
            with np.load(stem_path.with_suffix(".npz")) as f:
                images, q, dz = f["rgb"], f["q"], f["dz"]
            for j, state in enumerate(q):
                t = j * 8
                if state[6::7].min() >= CLOSED:
                    continue
                if missed:
                    end = row["pulse"][1]
                    if not end <= t < end + 40 or dz[:t].max() >= 0.01:
                        continue
                self.add(
                    job,
                    "auto",
                    z=self.image(compose(images[j])),
                    q=state,
                    u=clean_block(a, t),
                    bad=missed,
                )
        return hashes

    def export(self, out, manifest):
        self.flush()
        tensors = {"latents": torch.cat(self.features)}
        counts = {}
        for name, rows in self.groups.items():
            counts[name] = dict(Counter(self.tasks[r["task"]] for r in rows))
            if not rows:
                continue
            for key in rows[0]:
                value = torch.from_numpy(np.stack([r[key] for r in rows]))
                if not torch.isfinite(value).all():
                    raise ValueError(name)
                tensors[name + "/" + key] = value.contiguous()
        if len(tensors["latents"]) != self.size:
            raise ValueError("Incomplete feature bank")
        tmp = out.with_suffix(".part")
        save_file(tensors, tmp)
        tmp.replace(out)
        meta = dict(
            **manifest,
            counts=counts,
            images=self.size,
            tasks=self.tasks,
            train_examples={k: len(v) for k, v in self.groups.items()},
            sha256=digest(out),
        )
        write(out.with_suffix(".json"), meta)
        print(
            json.dumps(
                {k: meta[k] for k in ("images", "train_examples", "counts", "sha256")}
            ),
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/feedback"))
    p.add_argument(
        "--out", type=Path, default=Path("cache/feedback/contact.safetensors")
    )
    p.add_argument("--count", type=int)
    p.add_argument("--auto", type=int, default=40)
    p.add_argument(
        "--replay",
        action="store_true",
        help="Also fork real nominal FastWAM trajectories",
    )
    p.add_argument(
        "--choices",
        action="store_true",
        help="Include both outcomes of proposed recovery actions",
    )
    p.add_argument(
        "--crossed",
        action="store_true",
        help="Include both controls from both physical states",
    )
    p.add_argument(
        "--wait", type=int, default=0, help="Seconds to wait for per-scene harvesting"
    )
    args = p.parse_args()
    out, root = args.out, args.root
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(exist_ok=True, parents=True)
    sources, policies = {}, {}
    data = Data(load_encoder("cuda"), args.choices, crossed=args.crossed)
    jobs = list(cohort("train"))[: args.count]
    if not 0 <= args.auto <= len(jobs):
        p.error("Choose between 0 and the selected number of autonomous starts")
    for i, job in enumerate(jobs):
        scene = read(location(root, job) / "scene.json")
        directory = root / "harvest/expert" / job["task"] / str(job["start"])
        path = directory / "control.json"
        until = time.monotonic() + args.wait
        while not path.is_file() and time.monotonic() < until:
            time.sleep(2)
        row = read(path)
        if args.crossed and not row.get("crossed"):
            raise ValueError("Matched action comparisons were not collected")
        validate(row, job, scene)
        name = f"{job['task']}/{job['start']}"
        sources[name] = digest(path)
        if row["archive"]:
            if digest(directory / "data.npz") != row["archive"]:
                raise ValueError("Training recording changed")
            with np.load(directory / "data.npz") as f:
                data.expert(job, row, f)
        if i < args.auto:
            if fold(job["start"]) != "train":
                raise ValueError("Autonomous samples must be training-only")
            policies[name] = data.autonomous(root, job, scene)
            if args.replay:
                base = root / "harvest/release" / job["task"] / str(job["start"])
                control = base / "control.json"
                until = time.monotonic() + args.wait
                while not control.is_file() and time.monotonic() < until:
                    time.sleep(2)
                trial = read(control)
                if args.crossed and not trial.get("crossed"):
                    raise ValueError("Missing matched autonomous controls")
                record = read(
                    root
                    / "eval/release/train/normal"
                    / (name.replace("/", "-") + ".json")
                )
                validate(trial, job, scene, source="release", plan=record["commands"])
                sources["release/" + name] = digest(control)
                if trial["archive"]:
                    if digest(base / "data.npz") != trial["archive"]:
                        raise ValueError("Changed student recording")
                    with np.load(base / "data.npz") as f:
                        data.expert(job, trial, f)
        if i % 20 == 0:
            print(i, job["task"], data.size, flush=True)
    data.export(
        out, {"config": digest(CONFIG), "sources": sources, "policies": policies}
    )


if __name__ == "__main__":
    main()
