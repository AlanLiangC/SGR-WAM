"""Invariants for release-wide training, semantic supervision and scheduled native tests."""

import json

import numpy as np
import pytest
import torch

from sgr.flow import RollingBuffer
from sgr.large.data import Bank, schedule
from sgr.large.model import Config, LargeWAM
from sgr.large.prepare import windows
from sgr.large.train import Plateau
from sgr.large.vision import compact
from sgr.large.watch import Watch, complete


def test_complete_pass_across_ranks_keeps_tail():
    n = 771562
    a = schedule(n, 8, 120, 42, 1)
    assert a.shape == (804, 8, 120)
    order = a.flatten()
    assert torch.equal(torch.bincount(order[:n]), torch.ones(n, dtype=torch.long))
    assert torch.equal(order[n:], order[:278])
    assert torch.equal(a, schedule(n, 8, 120, 42, 1))
    assert not torch.equal(a, schedule(n, 8, 120, 42, 2))


def test_mask_and_time_alignment_cover_every_command():
    for size in (1, 8, 11, 24, 27, 80):
        q = np.ones((size + 1, 14), np.float32)
        q[:, 0] = np.arange(size + 1)
        q[10:, 6] = 0
        start, action, length, phase = windows(q[:-1], q[1:])
        np.testing.assert_array_equal(start, q[:-1:8])
        np.testing.assert_array_equal(
            np.concatenate([row[: min(8, t)] for row, t in zip(action, length)]), q[1:]
        )
        assert length[-1] == (size - 1) % 8 + 1
        assert phase.max() <= 1
        assert np.all(action[-1, length[-1] :] == q[-1])
    with pytest.raises(ValueError, match="alignment"):
        windows(q[:-1], q[:-1])


def test_unobserved_lift_has_no_gate_target_and_pairs_are_untouched():
    bank = Bank.__new__(Bank)
    bank.rows = torch.zeros(3, 357)
    bank.rows[:, 350:] = torch.tensor(
        [[24, 1, 0, 0, 0, 1, 1], [24, 2, 1, 0, 1, 1, 1], [24, 1, 2, 0, 1, 1, 1]]
    )
    bank.alt = torch.zeros(3, dtype=torch.long)
    bank.tokens = torch.ones(1, 3, 16)
    bank.latents = compact(torch.arange(3).float()[:, None])
    bank.pairs = torch.tensor([[1, 2]])
    bank.physical = torch.tensor([1, 2])
    bank.retry = torch.tensor([2])
    torch.manual_seed(123)
    x, _, _, _, _, labels = bank.batch(torch.zeros(120, dtype=torch.long))
    assert len(x) == 128 and x[120:124].flatten().tolist() == [1, 2, 1, 2]
    assert x[-2:].flatten().tolist() == [2, 2]
    assert labels[:120, 0].sum() > 0
    assert torch.equal(labels[:120, -1], 1 - labels[:120, 0])
    assert labels[120:, -1].all()


def test_plateau_needs_full_minimum_and_learning_rate_reductions():
    control = Plateau()
    for epoch in range(1, 40):
        assert not control.update(epoch, 1, 40)
        if epoch < 12:
            assert control.cuts == 0
    assert control.cuts == 3
    assert control.update(40, 1, 40)
    control = Plateau()
    for epoch in range(1, 121):
        assert not control.update(epoch, 0.98**epoch, 40)
    assert not control.cuts and control.best_epoch == 120
    with pytest.raises(ValueError):
        control.update(121, float("nan"), 40)


def test_all_objectives_backpropagate_and_streaming_reuses_state():
    cfg = Config(width=64, hidden=64, visual_layers=1, layers=1, text_dim=16)
    stats = {
        k: [v] * 14 for k, v in dict(q_mean=0, q_std=1, scale=1, low=-5, high=5).items()
    }
    net = LargeWAM(cfg, stats)
    x = torch.randn(3, 48, 24, 20)
    q = torch.randn(3, 14)
    actions = torch.randn(3, 24, 14)
    tokens = torch.randn(3, 8, 16)
    tokens[:, :2] = 0
    # Current positive, confirmed miss without a teacher, short verified recovery.
    labels = torch.tensor(
        [[0, 1, 1, 1, 0, 24, 1, 1], [1, 0, 0, 0, 1, 24, 1, 1], [1, 0, 1, 1, 1, 7, 0, 1]]
    ).float()
    loss, parts = net(x, x.flip(0), tokens, q, actions, labels)
    assert parts.shape == (5,) and torch.isfinite(parts).all() and (parts > 0).all()
    loss.backward()
    for name, p in net.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    net.eval()
    with torch.no_grad():
        goals = net.instruction(tokens).goals[:, 0]
        z = net.bottleneck(x, goals)
        ctx = net.context(z, goals, q, net.progress(z, goals).sigmoid())
        buf = RollingBuffer(net, torch.Generator().manual_seed(0), 0.25)
        assert buf.update(ctx, q).shape == (3, 8, 14) and buf.steps == 3
        assert torch.isfinite(buf.update(ctx, q + 0.1)).all() and buf.steps == 1


def test_native_scheduler_keeps_held_out_tests_for_frozen_weights(
    tmp_path, monkeypatch
):
    log = tmp_path / "validation.jsonl"
    log.write_text('{"epoch":1}\n{"epoch":2}\n{"epoch":10}\n{"epo')
    watch = Watch(tmp_path, ["0"])
    calls = []
    monkeypatch.setattr(watch, "batch", lambda *a: calls.append(a))
    assert not watch.poll()
    assert calls == [("dev", 1), ("dev", 10)]
    best = dict(epoch=6, path="checkpoints/epoch-0006")
    (tmp_path / "best.json").write_text(json.dumps(best))
    (tmp_path / "progress.json").write_text(
        json.dumps(dict(state="completed", epoch=40, best=best["path"]))
    )
    assert watch.poll()
    assert calls[-6:] == [
        ("dev", 40),
        ("dev", 6),
        ("confirm", 6),
        ("matched", 6),
        ("opened", 6),
        ("final", 6),
    ]
    path = tmp_path / "grab_roller-100.json"
    path.write_text(
        json.dumps(
            dict(task="grab_roller", seed=100, weights="abc", success=False, step=12)
        )
    )
    manifest = dict(weights_sha256="abc", step=12)
    assert not complete(tmp_path, "grab_roller", 100, manifest)
    for ext in (".mp4", ".npy"):
        path.with_suffix(ext).touch()
    assert complete(tmp_path, "grab_roller", 100, manifest)
    assert not complete(tmp_path, "grab_roller", 100, dict(manifest, step=13))
