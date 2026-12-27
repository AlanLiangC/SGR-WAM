from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sgr.endpoints import classify
from sgr.motor import CAMERAS, load_motor
from sgr.placement import Placement, adjust, PHASE
from sgr.placement_sim import jobs_for, needs_image
from sgr.policy import Policy


@pytest.mark.parametrize("sign", [-1, 1])
def test_candidate_offsets(sign):
    motor = SimpleNamespace(memory=torch.zeros(1, 28))
    motor.memory[0, 4] = 0.36 * sign
    motor.memory[0, 6] = 0.21
    before = motor.memory.clone()
    adjust(motor, 0)
    assert torch.equal(motor.memory, before)
    adjust(motor, 1)
    delta = (motor.memory - before)[0]
    assert torch.count_nonzero(delta) == 2
    assert torch.linalg.vector_norm(delta).item() == pytest.approx(0.001)
    normal = torch.tensor([-np.sin(0.21), np.cos(0.21)], dtype=torch.float32)
    assert (normal @ delta[23:25]).item() == pytest.approx(-0.001 * sign)
    adjust(motor, 2)
    torch.testing.assert_close(motor.memory, before, atol=1e-9, rtol=0)


@pytest.mark.parametrize("relay", [True, False])
def test_nominal_preserves_motor(relay):
    torch.set_num_threads(1)
    weights = SimpleNamespace(decoder=load_motor())
    a = Placement(weights, None, fixed=0)
    b = Policy(weights)
    for agent in (a, b):
        m = agent.motor
        m.memory[0, :8] = torch.tensor(
            [
                PHASE + 16 * relay - 5,
                -0.35 if relay else 0.25,
                -0.12,
                0.02,
                0.35,
                -0.17,
                0.08,
                1,
            ]
        )
        m.memory[0, 27] = float(relay)
        agent.step = 214
    obs = {
        "vision": {
            c: {"color": np.full((480, 640, 3), i + 1, dtype=np.uint8)}
            for i, c in enumerate(CAMERAS)
        }
    }
    for k in range(24):
        assert a.due() == (k == 5)
        if k == 5:
            assert needs_image(a)
        np.testing.assert_array_equal(a.act(obs), b.act(obs))
    assert a.placement["step"] == 219 and a.placement["hand"] == "right"
    assert a.placement["offset_mm"] == 0 and (a.frame == 3).all()
    a.reset()
    assert a.placement is None and a.frame is None


def test_assignment():
    jobs = jobs_for("collect", 0, 4, 2)
    assert sorted(jobs) == [
        (g, a, "slip" if g % 2 else "none") for g in [4, 5] for a in range(3)
    ]
    assert len(set(jobs_for("eval", 0, 48, 12))) == 48
    assert jobs_for("collect", 0, 4, 4)[:6] == jobs


def test_terminal_position_is_only_a_diagnostic():
    xyz = np.array([5, 1, -3])
    assert classify(True, True, xyz) == "success"
    assert classify(False, True, xyz) == "near_lid"
    assert classify(False, False, xyz) == "low_at_last_check"
    assert classify(False, True, xyz * 12) == "far"
