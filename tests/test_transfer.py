"""Recovery supervision, control routing and selection invariants."""

from contextlib import nullcontext

import pytest
import torch

from sgr.flow import RollingBuffer
from sgr.transfer.bank import continuation_rows
from sgr.transfer.contact import partition, teacher_of
from sgr.transfer.model import Correction
from sgr.transfer.policy import TransferPolicy
from sgr.transfer.select import ranking, verify


def adapter():
    return Correction(
        {
            k: [v] * 14
            for k, v in dict(q_mean=0, q_std=1, low=-3, high=3, scale=0.2).items()
        },
        continuation=True,
    )


def test_splits_and_native_teacher_exclude_failed_and_unmatched_branches():
    assert [partition(i) for i in range(21000, 22200, 100)] == ["train"] * 7 + [
        "dev"
    ] * 2 + ["test"] * 3
    cont = dict(success=False, initial_sha256="same")
    retry = dict(success=True, initial_sha256="same", terminal_dz=0.024)
    pair = dict(
        paired=True,
        normal=dict(dz=0.02),
        miss=dict(dz=0.001),
        cases=dict(miss_continue=cont, verified_retry=retry),
    )
    assert teacher_of(pair) == "verified_retry"
    for key, value in [
        ("initial_sha256", "other"),
        ("success", False),
        ("terminal_dz", 0.002),
    ]:
        changed = dict(
            pair, cases=dict(miss_continue=cont, verified_retry={**retry, key: value})
        )
        assert teacher_of(changed) is None
    cont["success"] = True
    assert teacher_of(pair) is None


def test_reentry_uses_observed_reclose_and_aligned_camera_time():
    q = torch.arange(0, 64, 4).float()[:, None].expand(-1, 14)
    rgb = torch.arange(0, 64, 8)
    u = torch.ones(64, 14)
    u[19:, 6] = 0
    seq = list(continuation_rows(rgb, q, u, 48))
    assert [r["keep"].item() for r in seq] == [True, True, False, False]
    assert all(r["z"].item() == r["q"][0].item() for r in seq)
    assert seq[0]["u"][11, 6] == 0
    assert len(list(continuation_rows(rgb, q, torch.ones_like(u), 24))) == 4


def test_visual_evidence_invariant_to_caption_and_backpropagates():
    torch.manual_seed(42)
    net = adapter()
    z = torch.randn(2, 2, 48, 24, 20)
    keep, miss = z.unbind(1)
    q = torch.rand(2, 14)
    u = torch.rand(2, 24, 14)
    v1 = net.observe(miss, torch.zeros(2, 1024))
    v2 = net.observe(miss, torch.randn(2, 1024))
    assert all(torch.equal(a, b) for a, b in zip(v1, v2))
    extra = dict(q=q, z=keep, origin=q - 0.1, keep=torch.tensor([True, False]), u=u)
    loss, metrics = net(keep, None, z, keep, None, q, u, extra)
    loss.backward()
    assert metrics.shape == (3,) and torch.isfinite(loss)
    for module in (
        net.encoder,
        net.follow,
        net.control,
        net.verify,
        net.future,
        net.recenter,
    ):
        assert sum(p.grad.abs().sum() for p in module.parameters()) > 0


def test_recheck_replaces_stale_tracking_state(monkeypatch):
    p = TransferPolicy.__new__(TransferPolicy)
    p.info = dict(recovery_horizon=24, noise_scale=0.25)
    p.net = p.adapter = adapter()
    p.flow = RollingBuffer(p.net, torch.Generator().manual_seed(12), 0.25)
    old = p.flow
    p.recovering, p.consecutive, p.caption = True, 24, None
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(
        p.adapter, "tracking", lambda *args: pytest.fail("out of support")
    )
    monkeypatch.setattr(p, "route", lambda *args: (None, {}))
    _, event = p.act(torch.zeros(1, 48, 24, 20), torch.zeros(1, 14), 0.0)
    assert p.flow is not old and p.flow.x is None and p.flow.generator is old.generator
    assert event["reverified"] and event["buffer_reset"] and not p.recovering


def test_selection_prioritizes_retention_and_checks_exact_initial_input():
    a = dict(normal=8, interrupted=0, miss=2, exhausted=0, detected=5, steps=100)
    assert ranking(a) > ranking(dict(a, normal=7, miss=8))
    assert ranking(a) > ranking(dict(a, exhausted=1))
    ref = dict(
        task="task",
        seed=1,
        branch="miss",
        instruction="grasp",
        prefix="q",
        initial={"rgb": "abc"},
        limit=160,
        control="ok",
        teacher="retry",
    )
    verify(ref, ref)
    for k in ("seed", "instruction", "initial", "prefix"):
        with pytest.raises(ValueError):
            verify({**ref, k: "bad"}, ref)
