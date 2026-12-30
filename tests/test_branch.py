"""Branch selection may use a proposed trajectory, never the terminal outcome."""

import numpy as np
import pytest
import torch

from sgr.binding.choice import fit, pose, preference, score
from sgr.feedback.branch import cohort, pool
from sgr.feedback.centering import Centered, center
from sgr.feedback.field import conflict, forecast, guide, horizon, retreat
from sgr.feedback.support import coordinates


def test_ranking_outcomes_and_ties():
    x = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]])
    m = fit(x, [1, -1, 0], 1.0)
    assert m["disagreements"] == 2
    assert score(m, x[0]) > 0 and score(m, x[2]) == 0
    assert score(m, preference(x[0], x[1])) == -score(m, preference(x[1], x[0]))
    with pytest.raises(ValueError):
        fit(x, [0, 0, 0], 1.0)


def test_support_preserves_aperture_but_wraps_revolute_joints():
    rng = np.random.default_rng(15)
    x = rng.normal(size=(7, 14))
    y = x.copy()
    y[:, [2, 8]] += 2 * np.pi
    np.testing.assert_allclose(coordinates(y), coordinates(x), atol=1e-10)
    np.testing.assert_allclose(
        pose(torch.tensor(y)).numpy(), coordinates(x), atol=1e-10
    )
    y[0, 6] += 0.1
    assert not np.allclose(coordinates(y), coordinates(x))


def test_whole_path_consensus_ignores_outliers():
    x = np.stack([np.full((24, 14), d) for d in [1.0, 1.1, 1.2, -90.0, 110.0]])
    np.testing.assert_allclose(pool(x, np.ones(14)), 1.1)
    np.testing.assert_allclose(pool(x[::-1], np.ones(14)), 1.1)


def test_view_conflict_needs_open_jaws_and_two_comparisons(monkeypatch):
    from sgr.feedback import field

    monkeypatch.setattr(field, "separation", lambda a, b: float(np.linalg.norm(a - b)))
    proposal = np.ones((96, 14))
    a, b = proposal[:24].copy(), proposal[24:48].copy()
    b[-1, 0] += 0.1
    anchor = {"confidence": 0.7}
    assert conflict(forecast(anchor, proposal, a, b))
    assert not conflict(forecast({"confidence": 0.1}, proposal, a, b))
    a[-1, 1] += 0.09
    assert not conflict(forecast(anchor, proposal, a, b))
    a[-1, 6] = 0.0
    assert forecast(anchor, proposal, a, b) is None


def test_rejoin_preserves_the_nearest_rotation_branch():
    u = np.zeros((96, 14), np.float32)
    q = u[23].copy()
    q[0] = 2 * np.pi + 0.1
    q[6] = 1.0
    path = guide(u, q, 72)
    assert path.shape == (72, 14)
    assert abs(path[0, 0] - q[0]) < 0.005 and abs(path[23, 0] - 2 * np.pi) < 1e-5
    assert path[0, 6] > 0.9 and path[23, 6] == 0.0
    assert np.array_equal(u, np.zeros_like(u))
    with pytest.raises(ValueError):
        guide(u, q, 32)


def test_recovery_horizon_excludes_validation():
    meta = {
        "tasks": ["t"],
        "episodes": [
            {"id": 0, "task": "t", "frames": 160},
            {"id": 19, "task": "t", "frames": 1000},
        ],
    }
    assert horizon(meta) == {"t": 240}
    home = np.ones(14, np.float32)
    u = np.ones((192, 14), np.float32)
    u[63:, 6] = 0.0
    u[:, 0] = np.arange(192) * 0.01
    original = u.copy()
    plan = retreat(u, home)
    assert plan.shape == (72, 14)
    np.testing.assert_array_equal(plan[-1, 6::7], 1.0)
    np.testing.assert_array_equal(u, original)


def test_bias_only_touches_active_base_rotations():
    u = np.zeros((24, 14), np.float32)
    u[:, 3] = np.linspace(0, 1, 24)
    raw = u.copy()
    bias = np.full((24, 2), 0.01, np.float32)
    y = center(u, bias)
    np.testing.assert_allclose(y[:, 0], -0.01)
    np.testing.assert_array_equal(y[:, 1:], u[:, 1:])
    np.testing.assert_array_equal(u, raw)
    pattern = []

    def request(x):
        if isinstance(x, str):
            return "weights"
        pattern.append(x["step"])
        return raw[None]

    actor = Centered(request, {"bias": bias})
    assert actor("text") == "weights"
    observations = (np.zeros((3, 1, 1, 3), np.uint8), raw[0])
    trace = np.vstack([actor(observations)[0] for _ in range(6)])
    np.testing.assert_array_equal(trace[24:], raw)
    np.testing.assert_array_equal(trace[:24], y)
    assert pattern == [0, 24]


def test_locked_test_start_count():
    tasks = [str(k) for k in range(50)]
    starts = cohort(tasks, 1310000, 12)
    assert len({(r["task"], r["start"]) for r in starts}) == 600
    assert (
        min(r["start"] for r in starts) == 1310000
        and max(r["start"] for r in starts) == 1311100
    )
    with pytest.raises(ValueError):
        cohort(tasks[:-1])
