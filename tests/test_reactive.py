"""CPU tests for the stateful parts of the policy and the semantic supervision."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sgr.data import reset_rows
from sgr.flow import RollingBuffer, rebase, staircase
from sgr.gpu import check_memory
from sgr.model import WAM, Config, losses
from sgr.observations import ACTION_DIM, CAMERAS, HEIGHT, WIDTH
from sgr.policy import Policy, advance
from sgr.prepare import fold, milestones


def test_cold_start_and_rolling_match_the_training_staircase():
    times, mask = staircase(torch.arange(6), 6, 4)
    torch.testing.assert_close(times[-1, ::4, 0], torch.arange(5, -1, -1) / 6)
    assert mask.sum((1, 2)).tolist() == [4, 8, 12, 16, 20, 24]
    assert not mask[0, 4:].any()

    class Endpoint:
        cfg = Config()
        scale = torch.ones(ACTION_DIM)

        def __init__(self):
            self.seen = []

        def velocity(self, context, x, t):
            self.seen.append(t.clone())
            return (context - x) / (1 - t)

    net = Endpoint()
    flow = RollingBuffer(net, torch.Generator().manual_seed(2), 1.0)
    q = torch.zeros(1, ACTION_DIM)
    clean = flow.update(torch.tensor(2.0), q)
    assert flow.steps == 6
    torch.testing.assert_close(torch.cat(net.seen), times)
    torch.testing.assert_close(clean, torch.full_like(clean, 2.0))
    before = flow.x.clone()
    new = flow.update(torch.tensor(-1.0), q + 0.1)
    assert flow.steps == 1
    torch.testing.assert_close(new, -torch.ones_like(new))
    torch.testing.assert_close(net.seen[-1], times[-1:])
    assert not torch.equal(flow.x[:, 4:], before[:, 4:])


def test_rebasing_preserves_command_and_noise():
    x, noise = torch.randn(2, 24, ACTION_DIM), torch.randn(2, 24, ACTION_DIM)
    p, q, scale = (
        torch.randn(2, ACTION_DIM),
        torch.randn(2, ACTION_DIM),
        torch.rand(ACTION_DIM) + 0.1,
    )
    t, _ = staircase(torch.tensor([5, 5]), 6, 4)
    old = torch.lerp(noise, (x - p[:, None]) / scale, t)
    new = torch.lerp(noise, (x - q[:, None]) / scale, t)
    torch.testing.assert_close(rebase(old, t, p, q, scale), new)


def test_gate_cannot_skip_or_advance_on_equality():
    cfg = Config(threshold=0.55)
    result = advance(
        torch.tensor([1, 1, 1, 11]), torch.tensor([0.1, 0.55, 0.56, 0.8]), cfg
    )
    assert result.tolist() == [1, 1, 2, 11]


def small_model():
    stats = {
        k: [float(v)] * ACTION_DIM
        for k, v in {
            "q_mean": 0,
            "q_std": 1,
            "scale": 0.2,
            "low": -2,
            "high": 2,
        }.items()
    }
    return WAM(Config(width=32, hidden=64, text_dim=16, layers=1, queries=2), stats)


def test_joint_objective_has_all_gradients_and_masks_failures():
    net = small_model()
    info = torch.tensor(
        [[0, 1, 0, 1, 1, 1], [1, 0, 1, 1, 1, 0], [0, 1, 0, 0, 0, 1]],
        dtype=torch.float32,
    )
    action = torch.randn(3, 24, ACTION_DIM, requires_grad=True)
    batch = (
        torch.randn(3, 324, 256),
        torch.randn(3, 324, 256),
        torch.randn(3, ACTION_DIM),
        action,
        info,
    )
    value, parts = losses(net, batch, torch.randn(2, 5, 16))
    value.backward()
    assert parts.shape == (5,) and torch.isfinite(parts).all()
    for p in net.parameters():
        if p.requires_grad:
            assert p.grad is not None and p.grad.isfinite().all()
        else:
            assert p.grad is None
    # An executed failure has a world-model gradient. It has no gradient
    # through the flow decoder, since the imitation mask is zero.
    net.zero_grad(set_to_none=True)
    info[:, 4] = 0
    value, parts = losses(net, batch, torch.randn(2, 5, 16))
    value.backward()
    assert parts[0] == 0
    assert all(p.grad.abs().sum() == 0 for p in net.expert.parameters())
    assert net.transition[-1].weight.grad.norm() > 0


def test_per_environment_state_and_fresh_instruction():
    net = small_model().eval()
    bank = {s: net.instruction(torch.randn(1, 6, 16)) for s in ("go", "other")}
    bundle = SimpleNamespace(
        net=net, device="cpu", instruction=bank.__getitem__, info={"noise_scale": 0.25}
    )
    a, b = Policy(bundle), Policy(bundle)
    image = np.zeros((len(CAMERAS), HEIGHT, WIDTH, 3), np.uint8)
    q = np.zeros(ACTION_DIM, np.float32)
    u, first = a.propose(image, q, "go")
    _, second = a.propose(image, q, "go")
    v, _ = b.propose(image, q, "go")
    np.testing.assert_allclose(u, v)
    assert (
        u.shape == (4, ACTION_DIM)
        and first["euler_steps"] == 6
        and second["euler_steps"] == 1
    )
    assert a.propose(image, q, "other")[1]["step"] == 0


def test_timing_alone_is_not_a_milestone():
    a = np.ones((50, ACTION_DIM))
    tip = np.zeros((50, 2, 3))
    tip[:, :, 2] = 0.92
    assert not milestones(a, tip, 50)
    a[15:35, 6] = 0
    tip[12:23, 0, 2] = 0.78
    assert milestones(a, tip, 50) == [(15, "contact"), (23, "lift"), (35, "release")]
    assert [fold(i) for i in (7, 8, 9)] == ["train", "val", "test"]


def test_reset_provenance_and_persistent_lift(tmp_path):
    src = {
        ("example", "ep"): {
            "text": 0,
            "events": [(2, "contact"), (9, "lift")],
            "split": "train",
        }
    }
    meta = {"sentences": ["x"]}
    path = tmp_path / "sample.json"

    def write(dz):
        path.write_text(
            json.dumps(
                {
                    "task": "example",
                    "source_demo": "ep",
                    "instruction": "x",
                    "mode": "reset",
                    "seed": 0,
                    "teacher": True,
                    "checkpoint": None,
                    "variant": "miss_retry",
                    "dz": dz.tolist(),
                }
            )
        )
        np.savez(
            path.with_suffix(".npz"),
            dz=dz,
            times=np.arange(0, 49, 4),
            q=np.zeros((13, ACTION_DIM)),
            rgb=np.zeros((13, 3)),
            action=np.zeros((48, ACTION_DIM)),
        )

    dz = np.zeros((13, 2))
    dz[-1, 0] = 0.04
    write(dz)
    with pytest.raises(ValueError):
        reset_rows(path, meta, src, "train")
    dz[-3:, 0] = 0.04
    write(dz)
    assert reset_rows(path, meta, src, "train")[-1][:, 3].all()
    with pytest.raises(ValueError):
        reset_rows(path, meta, src, "val")


def test_memory_floor_includes_live_tensors():
    with pytest.raises(RuntimeError):
        check_memory([[0, 1000, 900, 499, 850]], 50)
    assert check_memory([[0, 1000, 800, 500, 520]], 50)[0]["live_pct"] == 50
