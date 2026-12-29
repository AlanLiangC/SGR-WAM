"""Check release compatibility, native clocks, graph isolation and backward paths."""

import argparse
import json
from pathlib import Path

import torch
from nomoswam.semantic.rt_wam import prefill, velocity
from safetensors.torch import load_file

from . import stair
from .model import ContactWAM
from .rolling import Runtime, condition, denoise
from .rolling_data import Bank


@torch.no_grad()
def parity(core, batch):
    c = prefill(core, batch["z"][:, :, None], batch["state"], batch["text"])
    x = torch.randn_like(batch["u"], dtype=torch.bfloat16)
    sigma = torch.ones(len(x), 4, device=x.device) * 0.625
    a = velocity(core, c, x, (sigma[:, 0] * 1000).to(x.dtype))
    b = stair.velocity(core, c, x, sigma)
    err = (a - b).abs().max().item()
    print("Uniform clock maximum absolute difference", err, flush=True)
    torch.testing.assert_close(a, b, rtol=0.01, atol=0.005)
    sigma[:, 1] = 0.25
    if torch.equal(b, stair.velocity(core, c, x, sigma)):
        raise AssertionError("Expert ignores the clock")
    return err


def gradient(core, teacher, align, batch):
    align.zero_grad(set_to_none=True)
    loss, metrics = align(core, teacher, batch)
    params = list(align.policy.parameters())
    report = {}
    for name, term in (("flow", metrics[1]), ("effect", metrics[4])):
        grads = torch.autograd.grad(term, params, retain_graph=True)
        norm = torch.stack([g.float().square().sum() for g in grads]).sum().sqrt()
        if not torch.isfinite(norm) or norm <= 0:
            raise ValueError(f"Missing {name} gradient from the action expert")
        report[name] = norm.item()
        del grads
    loss.backward()
    for k, p in align.named_parameters():
        if p.grad is None or not torch.isfinite(p.grad).all():
            raise ValueError(k)
    if any(p.grad is not None for p in teacher.parameters()):
        raise ValueError("Frozen contact predictor was modified")
    report.update(
        total=loss.item(),
        flow_loss=metrics[1].item(),
        effect_loss=metrics[4].item(),
        parameters=sum(p.numel() for p in align.parameters()),
    )
    print("Gradient audit", report, flush=True)
    align.zero_grad(set_to_none=True)
    return report


@torch.inference_mode()
def compare_graph(rt, bank):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        # Keep only the language computation under autocast, as at serving time.
        batch = bank.batch(torch.arange(3, device=bank.device))
        prompt = rt.align.goals.instruction(batch["text"])
    starts = [torch.randn(1, stair.LENGTH, 14, device=bank.device) for _ in range(2)]
    saved = None
    for i in range(3):
        cold = i < 2
        x = starts[i] if cold else stair.shift(saved, torch.randn_like(saved[:, :8]))
        obs = tuple(batch[k][i : i + 1] for k in ("z", "q", "state", "text")) + (
            prompt[i : i + 1],
        )
        c = condition(rt.net, rt.align, rt.teacher, *obs)
        pred = denoise(rt.net, c, x, rt.steps, cold)
        graph = rt(x, cold, *obs)
        print("Graph difference", i, (pred - graph).abs().max().item(), flush=True)
        torch.testing.assert_close(graph, pred, rtol=0.01, atol=0.005)
        if i == 0:
            saved = graph
            backup = saved.clone()
        else:
            torch.testing.assert_close(saved, backup, rtol=0, atol=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("cache/rt50"))
    p.add_argument("--batch", type=int, default=8)
    args = p.parse_args()
    torch.manual_seed(127)
    index = json.loads((args.cache / "index.json").read_text())
    info = json.loads((args.model / "policy.json").read_text())
    teacher = ContactWAM(
        info["stats"], info["head"], choices=info.get("choices", False)
    )
    teacher.load_state_dict(load_file(args.model / "policy.safetensors"))
    teacher.eval().requires_grad_(False).cuda()
    cfg = {"layers": 12, "rank": 16, "steps": 2, "iso": 0.02, "effect": 0.05}
    rt = Runtime(cfg, None, teacher)
    bank = Bank(
        args.cache, index, index["episodes"][::550], rt.codec, torch.device("cuda")
    )
    batch = bank.batch(torch.arange(args.batch, device="cuda"))
    parity(rt.net, batch)
    rt.align.train().requires_grad_(True)
    gradient(rt.net, teacher, rt.align, batch)
    rt.align.requires_grad_(False).eval()
    compare_graph(rt, bank)
    print(
        "Checked streaming inference, peak MiB",
        torch.cuda.max_memory_allocated() // 2**20,
    )


if __name__ == "__main__":
    main()
