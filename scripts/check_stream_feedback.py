"""Isolate the warm action loss on two predeclared train forks. Never save weights."""

import argparse

import numpy as np
import torch

from sgr.e2e import RECOVERY, RUN, digest, read, write
from sgr.e2e.checkpoint import sample_signature
from sgr.e2e.decision import command_loss, diagnostics, preference, summary
from sgr.e2e.engine import seed_update
from sgr.e2e.optim import ShardedAdam
from sgr.streams import NAMES, config
from sgr.streams.bundle import experiment
from sgr.streams.data import Data
from sgr.streams.network import Model
from sgr.streams.policy import (
    Policy,
    decide,
    deterministic_context,
    fork_inputs,
    predict,
    prefix,
)


@torch.inference_mode()
def deployment(model, forks, tracks, batched):
    """Replay the same cached images and measured commands through the simulator policy."""
    outputs = []
    with deterministic_context(model):
        for i in range(len(forks["q"])):
            pair = {k: v[i : i + 1] for k, v in forks.items()}
            policy = Policy(model, "fork", lambda _, pair=pair: pair["text"][0])
            policy.reset("fork")

            # Match the online NumPy normalization and BF16 conversion exactly.
            def observe(z, q, policy=policy):
                state = model.codec.normalize(q.cpu().numpy())
                state = torch.as_tensor(state, device=q.device, dtype=torch.bfloat16)
                return policy.proposal(z, state, q, {})

            first, ticks = int(pair["first"][0]), int(pair["ticks"][0])
            for j in range(first, first + ticks):
                z, q, u = (tracks[k][j : j + 1] for k in ("z", "q", "u"))
                observe(z, q)
                # Teacher replay uses the measured command, not the model's proposal.
                policy.previous = z, q, u
                policy.t += 8
            prev = prefix(model, pair, tracks)
            if not torch.equal(policy.state, prev):
                raise ValueError("Training prefix and single-environment cache differ")
            b, eps = fork_inputs(pair, tracks)
            for k in range(2):
                part = {key: v[k : k + 1] for key, v in b.items()}
                state = predict(model, part, prev, eps[k : k + 1])
                policy.state = prev
                actual = observe(part["video"][:, :, 0], part["q"])
                x = model.solver.endpoint(state).float()
                expected = model.codec.decode(x[0].cpu().numpy())
                if not torch.equal(state, policy.state) or not np.array_equal(
                    actual, expected
                ):
                    raise ValueError(
                        "Training fork differs from the deployed single-environment step"
                    )
                outputs.append(x)
    x = torch.cat(outputs)
    delta = (x - batched.float()).abs()
    score, truth = preference(model, forks, x)
    train_score, _ = preference(model, forks, batched)
    if not torch.equal(score.sign(), train_score.sign()):
        raise ValueError("Batched execution changed which action the model prefers")
    return dict(
        single_exact=True,
        same_preference=True,
        correct=int((truth * score > 0).sum()),
        batch_mae=float(delta.mean()),
        batch_max=float(delta.max()),
    )


@torch.no_grad()
def held_out(model, data):
    """Score every decisive validation fork, without choosing training rows by its outcome."""
    raw = data.resets["val/choice"]["outcomes"]
    decisive = raw[:, :, 1].ne(raw[:, :, 0]).any(1)
    ids = decisive.nonzero().flatten()
    ticks = data.resets["val/choice"]["ticks"]
    ids = ids[ticks[ids].argsort(stable=True)]
    scores = []
    for ix in ids.split(model.config["micro"]):
        pair = data.pairs("val", "choice", ix, model.core.device)
        x = decide(model, pair, data.tracks)
        scores.append(diagnostics(*preference(model, pair, x)))
    totals = torch.stack(scores).sum(0)
    return summary(totals)


def probe(name):
    c = config(name)
    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    torch.use_deterministic_algorithms(True)
    _, key = experiment(c)
    accepted = read(RUN / "checks/accepted.json")
    if not accepted["passed"] or accepted["key"] != key:
        raise ValueError("Use the accepted inputs for this check")
    seed_update(c["seed"], device)
    model = Model(device, c)
    if sample_signature(model) != accepted["initialized"]:
        raise ValueError("Wrong initialization")
    data = Data(0, c["world"], c["seed"], device)
    album = data.resets["train/choice"]
    label = torch.tensor([[True, False], [False, True]])
    # Pick in archive order, without looking at model performance.
    ix = (album["outcomes"] == label).all((1, 2)).nonzero().flatten()[:2]
    forks = data.pairs("train", "choice", ix, device)
    tasks = read(RECOVERY.with_suffix(".json"))["tasks"]
    cases = [
        {
            "index": i,
            "task": tasks[int(album["task"][i])],
            "start": int(album["start"][i]),
            "ticks": int(album["ticks"][i]),
        }
        for i in ix.tolist()
    ]
    opt = ShardedAdam(model.parts(), c, 0, 1)
    opt.activate()
    if set(opt.active) != {"prior", "extra"}:
        raise ValueError("Only the SGR modules should move")
    print(name, "fixed training pairs", cases, flush=True)
    baseline = held_out(model, data)
    print(name, "validation before", baseline, flush=True)
    trace = []
    for i in range(33):
        opt.zero()
        x = decide(model, forks, data.tracks)
        if not i:
            before = x.detach().clone()
        loss = command_loss(model, forks, x)
        with torch.no_grad():
            score, truth = preference(model, forks, x)
            row = {
                "update": i,
                "loss": float(loss),
                "scores": score.tolist(),
                "correct": int((truth * score > 0).sum()),
                "separation": float((score[:, 1] - score[:, 0]).mean()),
            }
            trace.append(row)
            if i % 8 == 0:
                print(name, row, flush=True)
        if i < 32:
            (loss * c["decision_weight"]).backward()
            opt.step(c["lr"])
    after = held_out(model, data)
    print(name, "validation after", after, flush=True)
    replay = deployment(model, forks, data.tracks, x.detach())
    print(name, "online replay", replay, flush=True)
    with torch.no_grad():
        model.semantic.goals.inject[-1].weight.zero_()
        disabled = decide(model, forks, data.tracks)
        if not torch.equal(before, disabled):
            raise ValueError("Updates reached the frozen base or bypassed injection")
    out = {
        "key": key,
        "script": digest(__file__),
        "architecture": name,
        "cases": cases,
        "trace": trace,
        "validation_before": baseline,
        "validation_after": after,
        "deployment": replay,
        "injection_off_matches_start": True,
        "split": "train",
        "weights_saved": False,
    }
    if read(RUN / "checks/accepted.json")["key"] != key:
        raise ValueError("The verified experiment changed during the diagnostic")
    write(RUN / "checks/feedback.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=NAMES)
    probe(parser.parse_args().name)
