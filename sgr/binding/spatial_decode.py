"""Select temperatures on held-out trajectories and decode a fixed 48-command prefix."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from ..robotwin.scene import save
from .data import action_delta, split
from .evaluate import SEEDS, read, sha
from .generate import first_states, interpolate, validation_images
from .model import direction
from .outcomes import Hands
from .spatial import Spatial, heatmap

TAGS = ("local", "goal", "grounded")
TEMPERATURES = (0.008, 0.016, 0.024, 0.032, 0.048, 0.064)
WEIGHTS = (0.5, 1.0, 2.0, 4.0)


def pool(head, keys, uv, grid):
    """Return visual/action affinity and likelihood of the demonstrated hand locations."""
    z, heat = head
    agreement = direction(z) @ keys
    target = heatmap(uv, grid)
    logprob = heat[:, :4].log_softmax(-1)
    penalty = logprob.flatten(1) @ target.flatten(1).T / 4
    return agreement, penalty


def readout(logits, delta, scale, home):
    knots = (logits.softmax(-1) @ delta).reshape(len(logits), 6, 14) * scale + home[
        :, None
    ]
    return interpolate(home, knots)


class Decoder:
    @torch.inference_mode()
    def __init__(self, root, device):
        self.root = root
        self.device = device
        src = Path("cache/rt50")
        index = src / "index.json"
        signature = hashlib.sha256(index.read_bytes()).hexdigest()
        meta = read(index)
        self.meta = meta
        groups, self.val, _ = split(meta)
        self.norm = load_file(root / "normalization.safetensors", device=device)
        with np.load(root / "targets.npz") as f:
            if str(f["digest"]) != meta["control_sha256"]:
                raise ValueError("Invalid spatial labels")
            uv = torch.tensor(f["uv"], device=device)
            self.pose = f["pose"]
        cmd = src / "controls.npy"
        with cmd.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != meta["control_sha256"]:
                raise ValueError("Training targets changed")
        q = torch.from_numpy(np.load(cmd, mmap_mode="r")[:, :14].copy()).to(device)
        self.home = q[:1]
        self.q = q
        self.nets = {}
        self.runs = {}
        for kind in TAGS[:2]:
            self.nets[kind] = []
            for seed in SEEDS:
                site = root / "models" / f"{kind}-{seed}"
                info = read(site / "done.json")
                if (
                    info["index"],
                    info["selection"],
                    info["variant"],
                    info["seed"],
                ) != (signature, "retrieval", kind, seed):
                    raise ValueError("Changed trained model")
                net = Spatial(kind)
                weights = site / "model.safetensors"
                net.load_state_dict(load_file(weights))
                self.nets[kind].append(net.eval().to(device))
                self.runs[site.name] = {
                    "sha": hashlib.sha256(weights.read_bytes()).hexdigest(),
                    "epoch": info["selected"],
                    "epochs": len(info["history"]),
                    "params": info["params"],
                    "min_active": min(r["active_fraction"] for r in info["history"]),
                }
        self.items = {}
        for t in meta["tasks"]:
            ids = groups[t, 0]
            if set(ids) & set(self.val[t]) or len(ids) < 500:
                raise ValueError("Invalid training bank")
            start = torch.tensor(ids, device=device)
            if not torch.equal(q[start], self.home.expand(len(ids), -1)):
                raise ValueError("Expected a common robot home pose")
            target = q[start[:, None] + torch.arange(1, 7, device=device)]
            xy = uv[start[:, None] + torch.tensor([3, 6], device=device)].flatten(1, 2)
            delta = action_delta(q[start], target, self.norm["scale"])
            keys = {
                k: [direction(net.action(delta)).T.contiguous() for net in nets]
                for k, nets in self.nets.items()
            }
            self.items[t] = (delta, keys, xy)

    @torch.inference_mode()
    def features(self, task, view):
        _delta, keys, xy = self.items[task]
        k = self.meta["tasks"].index(task)
        language = self.norm["text"][k].expand(len(view), -1)
        state = ((self.home - self.norm["mean"]) / self.norm["std"]).expand(
            len(view), -1
        )
        scores = {}
        for name, nets in self.nets.items():
            pairs = []
            for net, key in zip(nets, keys[name], strict=True):
                _, z, _, heat = net.attend(view, language, state)
                pairs.append(pool((z, heat), key, xy, net.points))
            scores[name] = torch.stack([p[0] for p in pairs]).mean(0)
            if name == "goal":
                scores["location"] = torch.stack([p[1] for p in pairs]).mean(0)
        return scores

    @torch.inference_mode()
    def decode(self, t, scores, kind, tau, w):
        logits = (
            scores["local" if kind == "local" else "goal"] / tau
            + w * scores["location"]
        )
        return readout(
            logits,
            self.items[t][0],
            self.norm["scale"],
            self.home.expand(len(logits), -1),
        )

    @torch.inference_mode()
    def calibrate(self):
        tasks = self.meta["tasks"]
        ids = [i for t in tasks for i in self.val[t]]
        views = validation_images(self.meta, ids, self.device)
        hand = Hands()
        options = [
            (tag, tau, w)
            for tag in TAGS
            for tau in TEMPERATURES
            for w in (WEIGHTS if tag == "grounded" else (0.0,))
        ]
        targets = self.pose[np.asarray(ids) + 6]
        track = []
        raw = []
        correct = np.zeros(len(options), int)
        pos = 0
        for task in tasks:
            n = len(self.val[task])
            scores = self.features(task, views[pos : pos + n])
            u = torch.stack([self.decode(task, scores, *cfg) for cfg in options])
            knots = u[:, :, 7::8, :]
            idx = torch.as_tensor(self.val[task], device=self.device)
            y = self.q[idx[:, None] + torch.arange(1, 7, device=self.device)]
            err = (knots[:, :, None] - y[None, None]) / self.norm["scale"]
            labels = torch.arange(n, device=self.device)
            correct += (
                (err.square().mean((-1, -2)).argmin(-1) == labels).sum(-1).cpu().numpy()
            )
            track.append(u[:, :, -1].cpu().numpy())
            raw.append(
                ((knots - y) / self.norm["scale"]).square().mean((-1, -2)).cpu().numpy()
            )
            pos += n
        last = np.concatenate(track, axis=1)
        mse = np.concatenate(raw, axis=1).mean(1)
        results = []
        for i, (name, tau, w) in enumerate(options):
            e = 100 * np.linalg.norm(
                np.stack([hand(x) for x in last[i]]) - targets, axis=-1
            ).max(1)
            results.append(
                {
                    "mode": name,
                    "tau": tau,
                    "weight": w,
                    "nearest": int(correct[i]),
                    "mse": float(mse[i]),
                    "median_cm": float(np.median(e)),
                    "within_5": int((e <= 5).sum()),
                    "over_20": int((e > 20).sum()),
                }
            )
        # One scale for selecting both ablations, before the simulator results exist.
        chosen = {
            k: min(
                [r for r in results if r["mode"] == k],
                key=lambda r: (-r["within_5"], r["median_cm"]),
            )
            for k in TAGS
        }
        report = {
            "trials": list(TAGS),
            "runs": self.runs,
            "validation": len(ids),
            "chosen": chosen,
            "grid": results,
        }
        save(self.root / "calibration.json", report)
        print("Validation", chosen, flush=True)
        return chosen


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/spatial"))
    p.add_argument("--source", type=Path, default=Path("runs/generation"))
    args = p.parse_args()
    torch.set_num_threads(1)
    model = Decoder(args.root, "cuda")
    chosen = model.calibrate()
    tasks = model.meta["tasks"]
    ids, x, q = first_states(args.source, tasks, "cuda")
    if not torch.equal(q, model.home.expand_as(q)):
        raise ValueError("Home position changed")
    registry = {}
    for i, t in enumerate(sorted(tasks)):
        view = x[2 * i : 2 * i + 2]
        scores = model.features(t, view)
        for kind, r in chosen.items():
            cmds = model.decode(t, scores, kind, r["tau"], r["weight"]).cpu().numpy()
            dest = args.root / "prefix" / kind
            dest.mkdir(parents=True, exist_ok=True)
            for j, u in enumerate(cmds):
                key = "-".join(map(str, ids[2 * i + j]))
                np.save(dest / (key + ".npy"), u)
                registry.setdefault(key, {})[kind] = sha(u)
    save(args.root / "hashes.json", registry)
    print("Exported", len(registry), "layouts")


if __name__ == "__main__":
    main()
