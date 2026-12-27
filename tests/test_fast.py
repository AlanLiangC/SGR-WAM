"""Offline tests for the single-node trainer. No dataset or trained model needed."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sgr.general.attention import standardize
from sgr.general.data import records
from sgr.general.fast import options
from sgr.general.feature_cache import Sampler, _read, partition
from sgr.general.gpu import GIB, MIB, check_memory, layout
from sgr.general.model import Config, WAM
from sgr.general.steps import bind_gradients


def test_cli_contract(monkeypatch):
    monkeypatch.delenv("SGR_NEW_RUN", raising=False)
    default = options([])
    assert default.mode == "joint" and default.min_vram == 50
    assert (
        str(default.data) == "cache/loop-joint"
        and str(default.init) == "checkpoints/bc-five"
    )
    assert default.steps == 1400 and default.correction_share == 1 / 64
    baseline = options(["--mode", "bc"])
    assert str(baseline.data) == "cache/dense" and baseline.default_data
    joint = options(["--mode", "joint", "--batch", "64", "--benchmark"])
    assert str(joint.out) == "checkpoints/joint-run" and not joint.default_data
    assert joint.candidates == [64] and joint.check and joint.benchmark
    for invalid in (
        ["--batch", "0"],
        ["--min-vram", "49"],
        ["--benchmark", "--resume"],
    ):
        with pytest.raises(SystemExit):
            options(invalid)


def test_memory_floor_per_device():
    assert len(check_memory([[1, 100, 56, 50, 60], [0, 100, 80, 65, 80]], 50)) == 2
    with pytest.raises(RuntimeError, match="GPU 1"):
        check_memory([[0, 100, 90, 90, 90], [1, 100, 91, 49, 59]], 50)
    with pytest.raises(RuntimeError, match="GPU 2"):
        check_memory([[0, 100, 90, 90, 90], [2, 100, 49, 50, 61]], 50)


def test_layout_for_real_sizes():
    args = (324, 256), 8, 46068 * MIB, 43 * GIB, 50, "auto"
    dense = layout(96164, *args)
    between = layout(130000, *args)
    assert (between.partitions, between.spans) == (4, 3)
    assert (dense.partitions, dense.replicas, dense.dtype) == (1, 8, torch.float32)
    full = layout(1421609, *args)
    assert (full.partitions, full.replicas, full.dtype) == (8, 1, torch.bfloat16)
    with pytest.raises(ValueError, match="No useful"):
        layout(200, *args)


@pytest.mark.parametrize(
    "ranks,spans", [(1, 1), (2, 1), (4, 1), (8, 1), (4, 3), (8, 5)]
)
def test_shards_preserve_task_balancing_and_rare_rows(ranks, spans):
    sizes = [1, 3, 19, 90]
    stream = SimpleNamespace(tasks=[], refs=[])
    for task, size in enumerate(sizes):
        stream.tasks.extend([task] * size)
        stream.refs.extend((task, i) for i in range(size))
    mass = Counter()
    for rank in range(ranks):
        split = partition(stream, rank, ranks, spans)
        refs, intervals = split
        sampler = Sampler(split, {ref: i for i, ref in enumerate(refs)}, "cpu")
        assert 0 <= int(sampler.draw(100).min()) and int(sampler.draw(100).max()) < len(
            refs
        )
        for offset, start, length, last in intervals:
            for i in range(last + 1):
                fraction = min(i + 1, start + length) - max(i, start)
                mass[refs[offset + i]] += fraction / (ranks * length * len(sizes))
    for task, row in stream.refs:
        assert mass[task, row] == pytest.approx(1 / (len(sizes) * sizes[task]))


def test_staging_reads_only_ordered_training_rows(tmp_path):
    episodes = []
    for i, split in enumerate(("train", "train", "val", "test", "transfer")):
        rows = records(4, 3)
        rows["start"] = np.arange(4)
        rows["q"] = 100 * i + np.arange(4)[:, None]
        rows["rgb"] = rows["q"][:, 0, None, None, None, None].astype("uint8")
        rows["action"] = rows["q"][:, None] + 1
        rows["y"] = np.array([-1, 1, 0, -1])
        np.save(tmp_path / f"{i}.npy", rows, allow_pickle=False)
        episodes.append(dict(file=f"{i}.npy", split=split, text=i))
    rgb, info = _read(
        tmp_path, episodes, [(0, 0), (0, 3), (1, 1), (1, 2)], 3, pin=False
    )
    assert rgb[:, 0, 0, 0, 0].tolist() == [0, 3, 101, 102]
    assert info[:, 0].tolist() == [0, 3, 101, 102]
    assert info[:, 14].tolist() == [1, 4, 102, 103]
    assert info[:, -2].tolist() == [0, 0, 1, 1]
    assert info[:, -1].tolist() == [-1, -1, 1, 0]
    for i in (2, 3, 4):
        with pytest.raises(ValueError, match="Non-training"):
            _read(tmp_path, episodes, [(i, 0)], 3, pin=False)


def network(critic="full"):
    stats = dict(
        q_mean=[0] * 14, q_std=[1] * 14, low=[-1] * 14, high=[1] * 14, scale=[1] * 14
    )
    return WAM(Config(16, 4, width=32, critic=critic), stats)


@pytest.mark.parametrize("critic", ["full", "no_image", "no_action"])
def test_cached_policy_semantics_and_gradients(critic):
    torch.manual_seed(13)
    net = network(critic)
    with torch.no_grad():
        net.patch[0].bias.uniform_(-0.2, 0.2)
        net.patch[0].weight.uniform_(0.4, 1.4)
        net.read.in_proj_bias.uniform_(-0.5, 0.5)
    b = 3
    tokens = torch.randn(b, net.position.shape[1], 256)
    text, q, u = torch.randn(b, 16), torch.randn(b, 14), torch.randn(b, 3, 4, 14)
    before = [p.clone().detach() for p in net.parameters()]

    def compute(cached):
        net.zero_grad(set_to_none=True)
        grad = bind_gradients(net, joint=True) if cached else None
        torch.manual_seed(18)
        x = standardize(net, tokens) if cached else tokens
        context = net.encode_tokens(x, q, text, cached=cached)
        measured = net.encode_tokens(x, q, text, cached=cached, policy=not cached)
        logits = net.logits(measured, q, u)
        loss = net.flow_loss(context, q, u[:, 0]) + logits.mean()
        loss.backward()
        parts = torch.cat(
            [p.grad.flatten() for p in net.parameters() if p.requires_grad]
        )
        if cached:
            torch.testing.assert_close(grad, parts, rtol=0, atol=0)
        return context.policy.detach(), logits.detach(), loss.detach(), parts

    for raw, fast in zip(compute(False), compute(True), strict=True):
        torch.testing.assert_close(raw, fast, rtol=2e-5, atol=2e-6)
    for p, init in zip(net.parameters(), before, strict=True):
        assert torch.equal(p, init)
    net.zero_grad(set_to_none=True)
    bind_gradients(net, joint=False)
    assert net.flow[-1].weight.grad is not None
    assert net.command[0].weight.grad is None and net.effect[-1].weight.grad is None
