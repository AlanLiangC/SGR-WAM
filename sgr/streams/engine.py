"""Shared data schedule, sharded updates and a warm fork action loss."""

import math

import torch
import torch.distributed as dist

from ..e2e.decision import command_loss
from ..e2e.engine import Plan as Schedule
from ..e2e.engine import Phase, pieces, seed_update
from .policy import decide
from .solver import check_solver


class Plan(Schedule):
    def __init__(self, c, sizes):
        check_solver(c)
        n = c["ordinary"] + 2 * c["per_kind"]
        if (
            n % c["micro"]
            or min(
                c["ordinary"],
                c["per_kind"],
                c["micro"],
                c["log_interval"],
                c["validation_per_rank"],
            )
            < 1
            or c["evaluations_per_pass"] != c["checkpoints_per_pass"]
            or c["evaluations_per_pass"] < 1
            or min(c["paired_weight"], c["decision_weight"], c["semantic_weight"]) <= 0
            or not 0 <= c["recompute"] <= 30
            or c["world"] != len(sizes)
            or min(sizes) <= 0
            or c["joint_passes"] < 1
            or c["paired_interval"] < 1
            or not 0 < c["gate_floor"] <= 1
            or c.get("warm_paired_interval", c["paired_interval"]) < 1
        ):
            raise ValueError("Invalid coverage or microbatch schedule")
        self.config = c
        self.full = math.ceil(max(sizes) / c["ordinary"])
        self.batch = n * len(sizes)
        self.phases = []
        self.eval = set()
        self.save = set()
        start = 0
        for i, (name, weight) in enumerate(
            [("warm", c["warm_fraction"]), ("action", c["action_fraction"])]
            + [("joint", 1)] * c["joint_passes"]
        ):
            steps = math.ceil(weight * self.full)
            if steps <= 0:
                raise ValueError("Empty training phase")
            stage = Phase(name, i, start, start + steps)
            self.phases.append(stage)
            if name == "joint":
                for field, target in (
                    ("evaluations_per_pass", self.eval),
                    ("checkpoints_per_pass", self.save),
                ):
                    k = c[field]
                    target.update(
                        start + math.ceil(steps * j / k) for j in range(1, k + 1)
                    )
            else:
                self.eval.add(stage.stop)
                self.save.add(stage.stop)
            start += steps
        self.total = start


def update(model, opt, data, plan, done, *, inspect=False):
    stage = plan.phase(done)
    if stage.name != model.phase:
        raise ValueError("Wrong parameter group")
    c = plan.config
    device = model.core.device
    seed_update(c["seed"] + (done + 1) * data.world + data.rank, device)
    lr = plan.learning_rates(done)
    opt.zero()
    interval = (
        c.get("warm_paired_interval", c["paired_interval"])
        if stage.name == "warm"
        else c["paired_interval"]
    )
    b, aux = data.train_batch(
        stage.epoch,
        done - stage.start,
        stage.steps,
        c["ordinary"],
        c["per_kind"],
        device,
        pair_every=interval,
    )
    n = len(b["q"]) // c["micro"]
    metrics = []
    for chunk in pieces(b, c["micro"]):
        loss, values = model(chunk)
        (loss / n).backward()
        metrics.append(values)
    vals = torch.stack(metrics).sum(0)
    vals[:6] /= n
    if aux is not None:
        pair = model.paired(aux)[0]
        pair.backward()
        vals[0] += pair.detach()
        prediction = decide(model, aux["choice"], data.tracks)
        preference = c["decision_weight"] * command_loss(
            model, aux["choice"], prediction, data.world
        )
        preference.backward()
        vals[0] += preference.detach()
        vals = torch.cat([vals, torch.stack([pair.detach(), preference.detach()])])
    if data.world > 1:
        dist.all_reduce(vals)
        vals[:6] /= data.world
        vals[8:] /= data.world
    if not torch.isfinite(vals).all() or vals[7] != c["per_kind"] * data.world:
        raise FloatingPointError("Nonfinite loss, update canceled")
    norms = {}
    if inspect:
        for name, part in model.parts().items():
            p = list(part.parameters())
            if p[0].requires_grad:
                g = torch._foreach_norm([v.grad for v in p], 2)
                norm = torch.stack([v.float() for v in g]).norm().item()
                if not math.isfinite(norm) or norm <= 0:
                    raise ValueError(f"No finite gradient for {name}")
                norms[name] = norm
            elif any(v.grad is not None for v in p):
                raise ValueError(f"Gradient in a frozen part {name}")
    norm = opt.step(lr)
    loss, action, video, spatial, semantic, outcome, retry, count, *extras = (
        vals.tolist()
    )
    return {
        "loss": loss,
        "action": action,
        "video": video if stage.name == "joint" else None,
        "spatial": spatial,
        "semantic": semantic,
        "outcome": outcome,
        "pair_loss": extras[0] if extras else None,
        "choice_loss": extras[1] if extras else None,
        "retry": retry / count,
        "grad": float(norm),
        "lr": lr,
        "norms": norms,
    }
