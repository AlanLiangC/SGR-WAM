"""Train a small visual world model from successful demos and randomized RoboDojo rollouts."""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from .motor import ROOT
from .world import ACTIONS, CARRY, OutcomeModel

HORIZON = 60
LIFT = 0.08
# The probe goes up 25 mm. This threshold is diagnostic only, never a policy input.
PROBE = 0.012


@dataclass
class Examples:
    rgb: np.ndarray
    q: np.ndarray
    action: np.ndarray
    label: np.ndarray
    held: np.ndarray
    group: np.ndarray
    source: np.ndarray
    ids: np.ndarray

    @property
    def validation(self):
        return self.group % 5 == 4


def dataset(demos, *folders):
    rows = []
    with np.load(demos) as d:
        for key, rgb, q in zip(d["id"], d["first0"], d["first0_q"], strict=True):
            # Successful demos are positive, weak labels for the expert carry.
            rows.append((rgb, q, CARRY, True, True, key, "demo", key))
    for folder in folders:
        if not folder.is_dir():
            raise FileNotFoundError(folder)
    for path in sorted(
        (p for folder in folders for p in folder.glob("trial_*.npz")), key=lambda p: p.name
    ):
        idx = int(path.stem.split("_")[-1])
        with np.load(path) as d:
            if int(d["choice"]) != idx % 2 or bool(d["fault"]) != (idx % 4 >= 2):
                raise ValueError(f"Invalid trial assignment in {path}")
            at = int(d["at"])
            dz = d["coin"][:, 2] - d["coin"][0, 2]
            label = dz[at + HORIZON] >= LIFT
            rows.append(
                (
                    d["first0"],
                    d["first0_q"],
                    int(d["choice"]),
                    label,
                    dz[at] >= PROBE,
                    idx // 4,
                    "sim",
                    idx,
                )
            )
    result = Examples(*(np.stack(v) for v in zip(*rows, strict=True)))
    for source in np.unique(result.source):
        ids = result.ids[result.source == source]
        if len(np.unique(ids)) != len(ids):
            raise ValueError(f"Repeated {source} examples")
    return result


def fit(features, data, choose, steps):
    """Regularized binary cross entropy on the logged action only."""
    x = features[choose]
    a = torch.as_tensor(data.action[choose], device=x.device, dtype=torch.long)
    y = torch.as_tensor(data.label[choose], device=x.device, dtype=x.dtype)
    mean = x.mean(dim=0)
    scale = x.std(unbiased=False, dim=0).clamp_min(0.05)
    x = (x - mean) / scale
    linear = torch.nn.Linear(x.size(1), 2, device=x.device)
    torch.nn.init.zeros_(linear.weight)
    torch.nn.init.zeros_(linear.bias)
    opt = torch.optim.Adam(linear.parameters(), lr=0.01)
    for _ in range(steps):
        logits = linear(x).gather(1, a[:, None]).squeeze(1)
        loss = F.binary_cross_entropy_with_logits(logits, y) + 0.1 * linear.weight.square().sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    # Fold the training-set normalization into the classifier for deployment.
    with torch.no_grad():
        linear.weight.div_(scale)
        linear.bias.sub_(linear.weight @ mean)
    return linear.eval()


def scores(prediction, label, mask):
    p, y = prediction[mask], label[mask]
    if not len(p):
        return {"n": 0}
    b = p >= 0.5
    return dict(
        n=int(len(y)),
        positives=int(y.sum()),
        correct=int((b == y).sum()),
        fp=int((b & ~y).sum()),
        fn=int((~b & y).sum()),
        brier=float(np.mean((p - y) ** 2)),
    )


def metrics(pred, data):
    v = data.validation
    sim = data.source == "sim"
    result = {
        "demo": scores(pred[:, CARRY], data.label, v & ~sim),
        "carry_as_probe": scores(pred[:, CARRY], data.held, v & sim),
    }
    for action, name in enumerate(ACTIONS):
        result[name] = scores(pred[:, action], data.label, v & sim & (data.action == action))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--demos", type=Path, default=Path("cache/demos.npz"))
    p.add_argument("--rollouts", type=Path, default=Path("runs/trials"))
    p.add_argument("--extra-rollouts", type=Path, action="append", default=[])
    p.add_argument(
        "--weights", type=Path, default=ROOT / "checkpoints/torch/hub/checkpoints/resnet18-f37072fd.pth"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=300)
    # A few hundred crops fit comfortably on CPU; this is also the deployment
    # backend. CUDA can be selected explicitly for larger collections.
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = False
    t = time.monotonic()
    data = dataset(args.demos, args.rollouts, *args.extra_rollouts)
    sim = data.source == "sim"
    if not np.any(sim):
        p.error("Need randomized RoboDojo trials. See scripts/collect.sh.")
    for idx in np.unique(data.group[sim]):
        if set(data.ids[sim & (data.group == idx)] % 4) != set(range(4)):
            p.error(f"Incomplete counterfactual group {idx}")
    train = ~data.validation
    if not np.any(train & sim) or not np.any(data.validation & sim):
        p.error("Need training and validation trial groups")
    net = OutcomeModel().initialize(args.weights).to(args.device)
    with torch.no_grad():
        x = torch.cat(
            [net.encode(batch.to(args.device)) for batch in torch.from_numpy(data.rgb).split(64)]
        )
    elapsed = time.monotonic() - t
    print(f"Encoded {len(x)} frames in {elapsed:.2f}s")
    print("train", int(train.sum()), "validation", int((~train).sum()))
    report = dict(
        seed=args.seed,
        steps=args.steps,
        encoder="resnet18-f37072fd:layer1",
        horizon=HORIZON,
        lift_m=LIFT,
        diagnostic_m=PROBE,
        trained=int(sum(p.numel() for p in net.parameters() if p.requires_grad)),
        total=int(sum(p.numel() for p in net.parameters())),
        rows=len(x),
        train_demos=data.ids[train & ~sim].tolist(),
        train_trials=data.ids[train & sim].tolist(),
        val_demos=data.ids[~train & ~sim].tolist(),
        val_trials=data.ids[~train & sim].tolist(),
        diagnostics={},
    )
    args.out.mkdir(parents=True, exist_ok=True)
    for name, features, keep in [
        ("state", torch.from_numpy(data.q).to(args.device), train),
        ("state_sim", torch.from_numpy(data.q).to(args.device), train & sim),
        ("demos_only", x, train & ~sim),
        ("sim_only", x, train & sim),
        ("world", x, train),
    ]:
        head = fit(features, data, keep, args.steps)
        with torch.no_grad():
            pred = head(features).sigmoid().cpu().numpy()
        report["diagnostics"][name] = metrics(pred, data)
        if name == "demos_only":
            # No logged retries at all in this ablation.
            del report["diagnostics"][name]["retry"]
        print(name, report["diagnostics"][name])
        if name == "world":
            net.readout.load_state_dict(head.state_dict())
            save_file(net.cpu().state_dict(), args.out / "world.safetensors")
            np.savez(
                args.out / "predictions.npz",
                pred=pred,
                label=data.label,
                held=data.held,
                source=data.source,
                ids=data.ids,
                validation=data.validation,
                action=data.action,
            )
    (args.out / "train.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"Saved {report['trained']} trainable / {report['total']} total parameters to {args.out} in {time.monotonic() - t:.2f}s"
    )


if __name__ == "__main__":
    main()
