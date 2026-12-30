"""Hands, heatmaps and the closed-loop boundary of the spatial policy."""

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from sgr.binding.spatial import Spatial, grid, heatmap
from sgr.binding.spatial_decode import pool
from sgr.binding.targets import project_head
from sgr.feedback.intercept import motion, project, unproject
from sgr.feedback.kinematics import Grippers
from sgr.feedback.tracking import Online


def test_location_probability_preserves_an_explicit_offscreen_bin():
    p = grid()
    uv = torch.tensor([[[0.25, 0.6], [0.0, 1.0], [1.05, 0.5], [0.7, -0.01]]])
    t = heatmap(uv, p)
    assert t.shape == (1, 4, 321)
    torch.testing.assert_close(t.sum(-1), torch.ones(1, 4))
    assert torch.equal(t[0, :, -1], torch.tensor([0.0, 0.0, 1.0, 1.0]))
    assert (t[0, 2:, :-1] == 0).all()


def test_position_term_favors_matching_arm_and_time():
    p = grid()
    u = torch.tensor([[[0.1, 0.5], [0.7, 0.5], [0.3, 0.1], [0.9, 0.9]]])
    z = torch.ones(1, 128)
    maps = heatmap(u, p).clamp_min(1e-12).log()
    a, b = pool((z, maps), torch.ones(128, 2), torch.cat([u, u.flip(1)]), p)
    torch.testing.assert_close(a[0, 0], a[0, 1])
    assert b[0, 0] > b[0, 1]


def test_matched_architecture_only_changes_the_supervision():
    torch.manual_seed(19)
    plain = Spatial("local")
    torch.manual_seed(19)
    goal = Spatial("goal")
    assert sum(x.numel() for x in plain.parameters()) == 2999228
    args = (
        torch.randn(16, 48, 18, 20),
        torch.randn(16, 4096),
        torch.randn(16, 14),
        torch.randn(16, 84),
        torch.rand(16, 4, 2),
    )
    a, losses = plain(*args)
    b, other = goal(*args)
    torch.testing.assert_close(losses, other)
    torch.testing.assert_close((b - a).detach(), 0.1 * losses[2])
    b.backward()
    for layer in (goal.keys, goal.values, goal.missing):
        assert (
            torch.isfinite(layer.weight.grad).all()
            and layer.weight.grad.abs().sum() > 0
        )


def test_projection_round_trips_the_robot_frame():
    for pt in np.array([[0.55, 0.04, 0.84], [0.78, -0.11, 0.91], [0.88, 0.15, 0.79]]):
        np.testing.assert_allclose(project(pt), project_head(pt))
        np.testing.assert_allclose(unproject(project(pt), pt[-1]), pt, atol=1e-7)


def test_aloha_solver_keeps_orientation_and_other_arm():
    if (
        not os.environ.get("ROBOTWIN_ROOT")
        or not Path(os.environ["ROBOTWIN_ROOT"]).exists()
    ):
        pytest.skip("Local RoboTwin assets required")
    pytest.importorskip("pinocchio")
    from sgr.binding.outcomes import Hands

    fk, ref = Grippers(), Hands()
    rng = np.random.default_rng(87)
    for _ in range(8):
        u = rng.normal(size=14)
        np.testing.assert_allclose(fk(u), ref(u), atol=2e-8)
    for j in range(2):
        delta = np.array([0.002, 0.003, -0.004])
        q = fk.translate(u, j, delta)
        np.testing.assert_allclose(fk(q)[j] - fk(u)[j], delta, atol=1.0e-5)
        np.testing.assert_array_equal(q.reshape(2, 7)[1 - j], u.reshape(2, 7)[1 - j])
        a = fk.pose(j, q.reshape(2, 7)[j])[1]
        b = fk.pose(j, u.reshape(2, 7)[j])[1]
        np.testing.assert_allclose(a, b, atol=1.0e-5)


def test_no_tracking_for_early_contact_or_a_static_target(monkeypatch):
    from sgr.feedback import intercept

    monkeypatch.setattr(
        intercept, "hands", lambda: lambda q: np.array([[0.62, 0.04, 0.8]] * 2)
    )
    x = np.random.default_rng(79).integers(0, 256, (240, 320, 3), np.uint8)
    u = np.ones((96, 14), np.float32)
    assert motion(x, x, u) is None
    u[55:, 6] = 0.0
    assert motion(x, x, u) is None
    info = motion(x, np.roll(x, 11, axis=1), u)
    assert (
        info
        and info["arm"] == 0
        and info["contact"] == 55
        and info["shift"][1] < -0.015
    )
    u[20:, 13] = 0.0
    assert motion(x, np.roll(x, 11, axis=1), u) is None


@pytest.mark.parametrize("fire", [False, True])
def test_online_tracking_reads_two_frames_and_resumes_at_step_24(fire, monkeypatch):
    from sgr.feedback import pursuit

    calls = []

    def decide(first, current, u):
        calls.append((first[0, 0, 0], current[0, 0, 0]))
        return ({"arm": 1}, np.ones((16, 14), np.float32)) if fire else (None, None)

    monkeypatch.setattr(pursuit, "decide", decide)
    ticks = []

    def send(x):
        if isinstance(x, str):
            return "weights"
        if isinstance(x, dict):
            assert set(x) == {"rgb", "q", "anchor"}
            return {"signature": "signature", "inferred": "skill"}, np.zeros(
                (96, 14), np.float32
            )
        t = len(ticks) * 8
        ticks.append(t)
        return np.zeros((8, 14), np.float32), {
            "step": t,
            "retry": False,
            "latency_ms": 0,
        }

    actor = Online(send)
    assert actor("pick it up") == "weights"
    for t in range(0, 48, 8):
        u, e = actor((np.full((3, 2, 2, 3), t, np.uint8), np.zeros(14, np.float32)))
        np.testing.assert_array_equal(u, float(fire and 8 <= t < 24))
        assert e["retry"] == (fire and t == 8)
    assert calls == [(0, 8)] and ticks == list(range(0, 48, 8))
