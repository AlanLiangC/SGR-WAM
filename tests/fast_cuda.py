"""torchrun smoke checks. Uses synthetic tensors only, leaves no policy on disk."""

import os

import torch
import torch.distributed as dist

from sgr.general.fast import Update, fingerprint
from sgr.general.feature_cache import Cache, Sampler, torch_gather
from sgr.general.gather import gather
from sgr.general.model import Config, WAM
from sgr.general.steps import Step


def check_adam(device):
    # Only these two temporary tensors get updated. There is no WAM or dataset here.
    a = torch.nn.Parameter(torch.randn(32, 8, device=device))
    b = torch.nn.Parameter(a.detach().clone())
    a.grad, b.grad = torch.zeros_like(a), torch.zeros_like(b)
    mine, ref = (
        torch.optim.AdamW([p], lr=0.003, capturable=True, fused=True) for p in (a, b)
    )
    update = Update(mine, graphs=True)
    for i in range(6):
        grad = torch.randn_like(a)
        a.grad.copy_(grad)
        b.grad.copy_(grad)
        update()
        ref.step()
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        assert int(mine.state[a]["step"]) == i + 1
    for key in ("step", "exp_avg", "exp_avg_sq"):
        torch.testing.assert_close(
            mine.state[a][key], ref.state[b][key], rtol=0, atol=0
        )


def check_graph(device, joint):
    stats = dict(
        q_mean=[0] * 14, q_std=[1] * 14, low=[-1] * 14, high=[1] * 14, scale=[1] * 14
    )
    torch.manual_seed(4)
    net = WAM(Config(16, 4, width=32), stats).to(device).train()
    initial = fingerprint(net)
    rows = 32
    cache = object.__new__(Cache)
    cache.horizon = net.cfg.horizon
    cache.features = torch.randn(rows, net.position.shape[1], 256, device=device)
    cache.vectors = torch.randn(2, 16, device=device)
    cache.info = torch.randn(rows, (cache.horizon + 1) * 14 + 2, device=device)
    cache.info[:, -2:] = torch.randint(2, (rows, 2), device=device)
    ids = torch.randperm(rows, device=device)
    cache.gather = gather
    assert torch.equal(torch_gather(cache.features, ids), gather(cache.features, ids))
    sampler = Sampler(
        (list(range(rows)), [(0, 0, rows, rows - 1)]),
        dict(enumerate(range(rows))),
        device,
    )
    cache.samplers = [sampler] * (2 if joint else 1)
    rank = dist.get_rank()
    torch.cuda.manual_seed(129 + rank)
    step = Step(net, cache, 8, 1.0, graphs=True)
    torch.cuda.manual_seed(80 + rank)
    step()
    first = step.grad.clone()
    first_loss = step.total.clone()
    assert first.abs().max() > 0
    step()
    assert not torch.equal(step.grad, first), (
        "A repeated graph must draw new noise and samples"
    )
    second = step.grad.clone()
    second_loss = step.total.clone()
    step.total.zero_()
    torch.cuda.manual_seed(80 + rank)
    for grad, loss in ((first, first_loss), (second, second_loss)):
        step.backward()
        torch.testing.assert_close(grad, step.grad, rtol=2e-4, atol=2e-6)
        torch.testing.assert_close(loss, step.total, rtol=1e-5, atol=1e-6)
        master = grad.clone()
        dist.broadcast(master, src=0)
        torch.testing.assert_close(master, grad, rtol=0, atol=0)
    assert fingerprint(net) == initial, (
        "The graph must never update a model during a benchmark"
    )


def main():
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        with torch.cuda.stream(torch.cuda.Stream(device=device)):
            check_adam(device)
            for joint in (False, True):
                check_graph(device, joint)
            torch.cuda.synchronize()
        if not dist.get_rank():
            print(
                "OK: toy AdamW, BC/joint graph replay, RNG, synchronized gradients and untouched weights"
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
