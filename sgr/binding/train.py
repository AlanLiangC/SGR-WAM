"""Spatial prior fit used to initialize the goal embedding."""

import json
import math
import time

import torch
from safetensors.torch import save_file

from .data import schedule
from .model import Binding, direction


@torch.no_grad()
def validate(net, bank):
    # Initial query, same T5 input within a task, no access to any future image.
    ids = torch.cat(bank.val)
    y, text, q, u, _ = bank.batch(ids, False)
    with torch.autocast("cuda", torch.bfloat16):
        _, p, est = net.policy(y, text, q)
        a = net.action(u) if net.match else None
    picks, hits, pos = [], [], 0
    for group in bank.val:
        sl = slice(pos, pos + len(group))
        truth = torch.arange(len(group), device=u.device)
        picks.append((torch.cdist(est[sl], u[sl]).argmin(1) == truth).float())
        if net.match:
            prob = direction(p[sl]) @ direction(a[sl]).T
            hits.append((prob.argmax(1) == truth).float())
        pos += len(group)
    return {
        "mse": (est - u).square().mean().item(),
        "nearest": torch.cat(picks).mean().item(),
        "match": torch.cat(hits).mean().item() if hits else None,
    }


class TrainStep:
    def __init__(self, net, bank, ids):
        self.net = net
        self.bank = bank
        self.ids = ids.clone()
        self.graph = None

    def backward(self):
        self.net.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            loss, self.values = self.net(*self.bank.batch(self.ids, self.net.dynamics))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)

    def __call__(self, ids, step):
        self.ids.copy_(ids)
        if step == 8:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.backward()
        if self.graph is None:
            self.backward()
        else:
            self.graph.replay()
        return self.values


def fit(args, bank, memory, device, variant, seed, *, factory=Binding):
    out = args.root / "models" / f"{variant}-{seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "done.json").is_file():
        raise FileExistsError(f"Use a new output folder for a different study: {out}")
    torch.manual_seed(seed)
    net = factory(variant).to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0005, weight_decay=0.01, fused=True)
    tag = f"{variant}/{seed}"
    info = dict(
        **bank.info,
        variant=variant,
        seed=seed,
        params=sum(x.numel() for x in net.parameters()),
        gpu=memory.index,
        batch=args.batch,
        epochs=args.epochs,
        selection=args.selection,
    )
    print(tag, info, flush=True)
    step, best, selected = 0, float("inf"), 0
    history = []
    for epoch in range(1, args.epochs + 1):
        started = time.monotonic()
        order = schedule(bank.groups, seed + epoch, args.batch).to(device)
        if not step:
            runner = TrainStep(net, bank, order[0])
        sums = torch.zeros(3, device=device)
        for i, ids in enumerate(order.unbind()):
            phase = (epoch - 1 + i / len(order)) / args.epochs
            opt.param_groups[0]["lr"] = (
                0.0005
                * min((step + 1) / 150, 1)
                * (0.55 + 0.45 * math.cos(math.pi * phase))
            )
            sums.add_(runner(ids, step))
            opt.step()
            step += 1
        metrics = validate(net, bank)
        live = torch.cuda.memory_allocated(device) / memory.total
        if live < 0.5:
            raise RuntimeError("Active data and model below 50% of GPU memory")
        if args.selection == "mse":
            score = metrics["mse"]
        elif args.selection == "retrieval" and net.match:
            score = -metrics["match"]
        else:
            score = -metrics["nearest"]
        if not math.isfinite(score):
            raise ValueError("Nonfinite validation score")
        if score < best:
            best, selected = score, epoch
            save_file(
                {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()},
                out / "weights.tmp",
            )
            (out / "weights.tmp").replace(out / "model.safetensors")
        row = dict(
            epoch=epoch,
            step=step,
            losses=(sums / len(order)).tolist(),
            **metrics,
            seconds=round(time.monotonic() - started, 2),
            active_fraction=round(live, 4),
        )
        print(tag, json.dumps(row, allow_nan=False), flush=True)
        history.append(row)
        if epoch >= 6 and epoch - selected >= 3:
            break
    (out / "done.json").write_text(
        json.dumps(
            dict(info, selected=selected, history=history), indent=2, allow_nan=False
        )
        + "\n"
    )
