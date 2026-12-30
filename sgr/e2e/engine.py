"""Training schedule, reproducible microbatch accumulation, and validation from noise."""

import math
from dataclasses import dataclass

import torch
import torch.distributed as dist
from nomoswam.semantic.rt_wam import DTYPE, prefill

from ..feedback.rolling import denoise
from .data import order, select
from .decision import decide, decision_loss, summary
from .policy import uniform


@dataclass(frozen=True)
class Phase:
    name: str
    epoch: int
    start: int
    stop: int

    @property
    def steps(self):
        return self.stop - self.start


class Plan:
    def __init__(self, c, sizes):
        n = c["ordinary"] + 2 * c["per_kind"]
        if (
            n % c["micro"]
            or min(c["ordinary"], c["per_kind"], c["micro"], c["substeps"]) < 1
            or not 0 < c["rolling_fraction"] < 1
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

    def phase(self, done):
        return next(p for p in self.phases if p.start <= done < p.stop)

    def learning_rates(self, done):
        # Independent warmup when a new group is unfrozen. No LR discontinuity
        # for groups already being optimized.
        lr = {}
        for key, base in self.config["lr"].items():
            idx = 0 if key in ("prior", "extra") else 1 if key == "action" else 2
            start = self.phases[idx].start
            duration = self.total - start
            warm = min(self.phases[0].steps, max(1, round(0.03 * duration)))
            t = done + 1 - start
            frac = max(0, t - warm) / max(1, duration - warm)
            scale = max(0, min(1, t / warm)) * (0.55 + 0.45 * math.cos(math.pi * frac))
            lr[key] = base * scale
        return lr

    def description(self):
        return {
            "phases": [p.__dict__ for p in self.phases],
            "global_batch": self.batch,
            "steps_per_pass": self.full,
            "total": self.total,
            "eval": sorted(self.eval),
            "checkpoints": sorted(self.save),
        }


def seed_update(seed, device):
    torch.random.default_generator.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)


def pieces(batch, micro):
    for i in range(0, len(batch["q"]), micro):
        yield {k: v[i : i + micro] for k, v in batch.items()}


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
        preference = c["decision_weight"] * decision_loss(
            model, aux["choice"], data.world
        )
        preference.backward()
        vals[0] += preference.detach()
        vals = torch.cat([vals, torch.stack([pair.detach(), preference.detach()])])
    if data.world > 1:
        dist.all_reduce(vals)
        vals[:6] /= data.world
        vals[8:] /= data.world
    if not torch.isfinite(vals).all():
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


def prediction_errors(model, b, steps):
    q = model.norm(b["q"], "state").to(DTYPE)
    cache = prefill(model.core, b["video"][:, :, :1], q, b["text"])
    p = model.semantic_context(b, q)
    n = len(q)
    noise = torch.randn(n, 32, 14, device=q.device)
    rolling = denoise(model.core, (cache, p["residual"]), noise, steps, True)
    same = uniform(model.core, cache, noise, p["residual"])
    valid = torch.arange(8, device=q.device) < b["length"][:, None]
    truth = model.norm(b["u"][:, :8], "action")

    def mae(x):
        per_command = (x[:, :8] - truth).abs().mean(-1)
        return ((per_command * valid).sum(1) / valid.sum(1)).sum()

    return torch.stack([mae(rolling), mae(same), q.new_tensor(n, dtype=torch.float32)])


@torch.inference_mode()
def validate(model, data):
    """Paired measurements and normalized 8-command MAE, starting from pure noise."""
    device = model.core.device
    model.eval()
    c = model.config
    n = c["validation_per_rank"]
    ids = data.val[order(len(data.val), n, c["seed"] + data.rank)]
    micro = c["micro"]
    values = []
    seed_update(c["seed"] + data.rank * 7 + 74231, device)
    for name in ("ordinary", "retry"):
        if name == "ordinary":
            batches = (
                data.demos(i, torch.zeros_like(i), device) for i in ids.split(micro)
            )
        else:
            m = len(data.resets["val/retry"]["q"])
            idx = torch.arange(data.rank, m, data.world)
            batches = (
                data.resets_batch("val", "retry", i, device) for i in idx.split(micro)
            )
        values.append(
            torch.stack(
                [prediction_errors(model, b, c["substeps"]) for b in batches]
            ).sum(0)
        )
    pairs = {}
    for name in ("pair", "choice"):
        m = len(data.resets["val/" + name]["q"])
        pairs[name] = data.pairs(
            "val", name, torch.arange(data.rank, m, data.world), device
        )
    _, scores, branch, _ = model.paired(pairs)
    candidates = pairs["choice"]
    outcomes = torch.stack(
        [
            decide(model, select(candidates, idx))
            for idx in torch.arange(len(candidates["q"]), device=device).split(2)
        ]
    ).sum(0)
    good, bad = scores.unbind(1)
    clear = pairs["pair"]["clear"]
    hits = ((good < 0) & (bad >= 0) & clear).sum()
    correct = ((branch < 0) == pairs["choice"]["outcomes"]).sum()
    stats = torch.cat(
        [
            *values,
            torch.stack(
                [hits, clear.sum(), correct, correct.new_tensor(branch.numel())]
            ).float(),
        ]
    )
    if data.world > 1:
        dist.all_reduce(stats)
        dist.all_reduce(outcomes)
    if not torch.isfinite(stats).all() or not torch.isfinite(outcomes).all():
        raise FloatingPointError("Invalid validation score")
    a, b, an, r, s, rn, h, k, t, l = stats.tolist()
    if an != n * data.world or rn != len(data.resets["val/retry"]["q"]):
        raise ValueError("Partial validation")
    model.configure(model.phase)
    return {
        "action": a / an,
        "common": b / an,
        "retry": r / rn,
        "retry_common": s / rn,
        "pair": h / k,
        "pair_hit": int(h),
        "pair_n": int(k),
        "outcome": t / l,
        "outcome_n": int(l),
        "n": int(an),
        "retry_n": int(rn),
        "decision": summary(outcomes[0]),
        "decision_common": summary(outcomes[1]),
    }
