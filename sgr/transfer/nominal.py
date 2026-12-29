"""Prespecified nominal action diagnostics on the original twelve validation trajectories."""

from pathlib import Path
from types import SimpleNamespace
import json
import torch
from safetensors.torch import load_file, save_file
from ..large.vision import compact
from ..large.model import Config, LargeWAM
from ..large.validate import measure
from ..large.train import digest, write


def read(path):
    return json.loads(path.read_text())


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    root = Path("runs/transfer")
    pilot = Path("runs/rt50/checkpoints")
    selected = read(root / "selected.json")
    meta = read(root / selected["path"] / "policy.json")
    aux = load_file("cache/rt50/native.safetensors", device="cuda:0")
    bank = SimpleNamespace(
        tokens=aux["tokens"],
        latents=compact(aux["latents"]),
        rows=aux["rows"],
        val=torch.where(aux["rows"][:, 354] >= 2)[0],
    )
    net = LargeWAM(Config(**meta["config"]), meta["stats"]).cuda()
    candidates = [(57,), (50, 57, 60), (48, 49, 50, 57, 60, 65)]
    metrics = []
    best = float("inf")
    out = root / "nominal"
    out.mkdir(exist_ok=True)
    for epochs in candidates:
        weights = {}
        for epoch in epochs:
            path = pilot / f"epoch-{epoch:04}"
            manifest = read(path / "policy.json")
            if (
                manifest["index"] != meta["index"]
                or digest(path / "policy.safetensors") != manifest["weights_sha256"]
            ):
                raise ValueError(path)
            params = load_file(path / "policy.safetensors", device="cuda:0")
            for name, v in params.items():
                if name not in weights:
                    weights[name] = v.clone()
                else:
                    weights[name].add_(v)
        for v in weights.values():
            v.div_(len(epochs))
        net.load_state_dict(weights)
        for noise in [0.25, 0.0, 0.1, 0.5]:
            checks = [
                measure(net, bank, seed=i, noise_scale=noise) for i in (0, 483, 1103)
            ]
            item = dict(
                epochs=epochs,
                noise=noise,
                **{k: sum(x[k] for x in checks) / len(checks) for k in checks[0]},
            )
            metrics.append(item)
            # Keep action and recovery metrics separate. Reject a >5% increase in retry error.
            if (
                item["retry_l1"] <= metrics[0]["retry_l1"] * 1.05
                and item["demo_l1"] < best
            ):
                best = item["demo_l1"]
                winner = item
                saved = {k: v.clone() for k, v in weights.items()}
            print(epochs, noise, item["demo_l1"], item["retry_l1"], flush=True)
    write(out / "scores.json", dict(choices=metrics, selected=winner))
    if winner == metrics[0]:
        return
    parent = out / "trunk"
    parent.mkdir(exist_ok=True)
    trunk = parent / "policy.safetensors"
    save_file(saved, trunk)
    updated = read(pilot / "epoch-0057/policy.json")
    updated.update(
        weights_sha256=digest(trunk),
        average=winner["epochs"],
        noise_scale=winner["noise"],
    )
    write(parent / "policy.json", updated)
    model = out / "policy"
    model.mkdir(exist_ok=True)
    if not (model / "policy.safetensors").exists():
        (model / "policy.safetensors").hardlink_to(
            root / selected["path"] / "policy.safetensors"
        )
    meta["adaptation"].update(base="../trunk", base_digest=updated["weights_sha256"])
    meta.update(
        nominal=winner,
        noise_scale=winner["noise"],
        correction_noise=meta["noise_scale"],
    )
    write(model / "policy.json", meta)
    print("Selected", winner, flush=True)


if __name__ == "__main__":
    main()
