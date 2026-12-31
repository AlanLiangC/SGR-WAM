"""Evaluate exported stream weights on recorded validation branches, without fitting.

Set SGR_RUN, source scripts/e2e_env.sh, and include the pinned OneFlow src when needed.
All policies use observed prefix commands. No expert action after the fork is supplied.
"""

import argparse

import torch
from nomoswam.semantic.rt_wam import DTYPE, prefill

from sgr.e2e import RUN, RECOVERY, digest, read, write
from sgr.e2e.checkpoint import load_export
from sgr.e2e.decision import diagnostics, summary
from sgr.streams import config, NAMES
from sgr.streams.bundle import experiment
from sgr.streams.data import Data
from sgr.streams.history import check_history
from sgr.streams.network import Model
from sgr.streams.policy import advance, prefix, fork_inputs
from sgr.streams.validation import retries
from e2e_feedback_probe import separated


def zero_gap(module, args):
    # Semantic.forward concatenates [spatial key, evidence minus prediction, signals].
    (x,) = args
    if x.shape[-1] != 128 + 192 + 4:
        raise ValueError("Semantic interface changed")
    x = x.clone()
    x[:, 128:-4] = 0
    return (x,)


class Probe(Model):
    variant = "full"

    def semantic_context(self, b, state):
        if self.variant == "off":
            return {"residual": state.new_zeros((len(state), 1, 1))}
        if self.variant == "no_history":
            b = dict(b, has_past=torch.zeros_like(b["has_past"]))
        if self.variant == "no_gap":
            with self.semantic.condition.register_forward_pre_hook(zero_gap):
                return super().semantic_context(b, state)
        return super().semantic_context(b, state)


def branch(model, c, tr):
    # Compare variants at a common joint state. Each variant regenerates its own
    # prefix. The last two diagnostics intervene only at the final transition.
    b, eps = fork_inputs(c, tr)
    q = b["q"]
    norm = model.norm(q, "state").to(DTYPE)
    cache = prefill(model.core, b["video"], norm, b["text"])

    def predict(h, r):
        x = advance(model, cache, r, h, eps, q)
        return model.solver.endpoint(x).float()

    results = {}
    for mode in ("full", "no_gap", "no_history", "off"):
        model.variant = mode
        h = prefix(model, c, tr).repeat_interleave(2, 0)
        p = model.semantic_context(b, norm)
        r = p["residual"]
        results[mode] = predict(h, r)
        if mode == "full":
            risk = p["fail"].sigmoid().view(-1, 2)
            results["last_off"] = predict(h, torch.zeros_like(r))
            # Switch only the final SGR residual across the two physical states.
            swapped = r.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)
            results["last_swap"] = predict(h, swapped)
    return results, risk


@torch.inference_mode()
def evaluate(model, data):
    device = model.core.device
    bank = data.resets["val/choice"]
    order = bank["ticks"].argsort(stable=True)
    outputs = {}
    risk = []
    for ix in order.split(model.config["micro"]):
        c = data.pairs("val", "choice", ix, device)
        preds, prob = branch(model, c, data.tracks)
        risk.append(prob)
        for mode, x in preds.items():
            outputs.setdefault(mode, []).append(x)
        print("Scored", sum(len(x) for x in risk), "validation pairs", flush=True)
    c = data.pairs("val", "choice", order, device)
    risk = torch.cat(risk)
    full = torch.cat(outputs["full"])
    metrics = {}
    projections = {}
    for mode, xs in outputs.items():
        actions = torch.cat(xs)
        scores, truth, share = separated(model, c, actions)
        if not torch.isfinite(scores).all():
            raise FloatingPointError(mode)
        projections[mode] = scores
        detail = {
            k: summary(diagnostics(s, truth))
            for k, s in zip(("all", "arms", "grippers"), scores.unbind(-1), strict=True)
        }
        detail["same_as_risk"] = int(((scores[..., 0] > 0) == (risk >= 0.5)).sum())
        detail["same_as_full"] = int(
            ((scores[..., 0] > 0) == (projections["full"][..., 0] > 0)).sum()
        )
        detail["delta_mae"] = float((full - actions).abs().mean())
        metrics[mode] = detail
        print(
            mode,
            detail["all"],
            detail["arms"]["retry_hits"],
            detail["same_as_risk"],
            flush=True,
        )

    # Recovery chains include observed actions and images from that chain.
    # The model's stream state starts cold once, then carries for two ticks.
    samples = len(data.resets["val/retry"]["q"])
    if samples % 3:
        raise ValueError("Incomplete recovery archive")
    for mode in ("full", "no_gap", "no_history", "off"):
        model.variant = mode
        err = torch.stack(
            [
                retries(model, data, ix)
                for ix in torch.arange(0, samples, 3).split(model.config["micro"])
            ]
        ).sum(0)
        metrics[mode]["recovery_mae_per_tick"] = (err / (samples // 3)).tolist()
        metrics[mode]["recovery_mae"] = float(err.sum() / samples)

    tasks = read(RECOVERY.with_suffix(".json"))["tasks"]
    rows = [
        {
            "index": ix,
            "task": tasks[int(c["task"][j])],
            "start": int(c["start"][j]),
            "tick": int(c["ticks"][j]),
            "gripper_share": float(share[j]),
            "label": truth[j].tolist(),
            "risk": risk[j].tolist(),
            "scores": {k: v[j].tolist() for k, v in projections.items()},
        }
        for j, ix in enumerate(order.tolist())
    ]
    return dict(metrics=metrics, records=sorted(rows, key=lambda row: row["index"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=NAMES)
    p.add_argument("--export", choices=["best", "final"], default="best")
    args = p.parse_args()
    c = config(args.name)
    torch.cuda.set_device(0)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda", 0)
    done = read(RUN / "done.json")
    _, key = experiment(c)
    if key != done["key"] or done["architecture"] != args.name:
        raise ValueError("Run inputs changed")
    check_history()
    model = Probe(device, c).eval()
    row = load_export(model, args.export)
    step = done["selected" if args.export == "best" else "step"]
    val = read(RUN / f"validation/step-{step:07}.json")
    if row["key"] != key or row["step"] != step or row["replica"] != val["replica"]:
        raise ValueError("Bad checkpoint")
    data = Data(0, c["world"], c["seed"], device)
    results = evaluate(model, data)
    ref = val["validation"]
    got = results["metrics"]["full"]
    if any(
        got["all"][k] != ref["decision"][k]
        for k in ref["decision"]
        if k.endswith(("_hits", "_n"))
    ):
        raise ValueError("Batched reproduction disagrees with recorded decision counts")
    if abs(got["recovery_mae"] - ref["retry"]) > 0.0005:
        raise ValueError("Batched recovery error differs from validation")
    out = RUN / f"checks/forks-{args.export}.json"
    write(
        out,
        dict(
            key=key, step=step, weights=row["sha"], script=digest(__file__), **results
        ),
    )
    print("Verified", out, flush=True)


if __name__ == "__main__":
    main()
