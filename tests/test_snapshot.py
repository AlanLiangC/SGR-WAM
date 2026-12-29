"""A different initial condition must not be counted as a same-scene trial."""

import json
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from sgr import fitcheck
from sgr.simulation.snapshot import digest
from sgr.snapshot_report import control_check, verify_initial


def sample():
    return {
        "rgb": np.zeros((3, 3, 3, 3), dtype=np.uint8),
        "q": np.ones(14, dtype=np.float32),
        "button/dof_positions": np.array([0.005], dtype=np.float32),
        "arm0/dof_velocities": np.zeros(8, dtype=np.float32),
        "cam_left_wrist/T": np.eye(4),
    }


@pytest.mark.parametrize(
    "field", ["q", "button/dof_positions", "arm0/dof_velocities", "cam_left_wrist/T"]
)
def test_reject_even_one_float_step(field):
    initial = sample()
    candidate = sample()
    candidate["fresh"] = candidate["rgb"]
    candidate[field][0] = np.nextafter(candidate[field][0], np.float32(1.5))
    with pytest.raises(RuntimeError, match="Initial state mismatch"):
        verify_initial(initial, candidate, True)


def test_sensor_snapshot_and_live_render_cannot_be_interchanged():
    initial = sample()
    candidate = sample()
    candidate["fresh"] = candidate["rgb"] + 1
    stored = verify_initial(initial, candidate, True)
    assert stored["exact_rgb"]
    assert stored["fresh_rgb_mae"] == 1
    with pytest.raises(AssertionError):
        verify_initial(initial, candidate, False)
    candidate["rgb"] = candidate["fresh"]
    rendered = verify_initial(initial, candidate, False)
    assert not rendered["exact_rgb"]
    assert rendered["physical_and_q_sha256"] == stored["physical_and_q_sha256"]
    with pytest.raises(AssertionError):
        verify_initial(initial, candidate, True)


def test_repeated_control_catches_drift_after_reset():
    reset = sample()
    source = {key: np.stack([reset[key]] * 5) for key in ("q", "rgb")}
    source["action"] = source["q"].copy()
    control = dict(
        rgb=source["rgb"].copy(),
        q=source["q"].copy(),
        action=source["action"][:4].copy(),
    )
    control["rgb"][2] += 1
    checked = control_check(source, control, reset)
    assert checked["q_exact"]
    assert checked["rgb_mae_by_step"] == [0, 0, 1, 0, 0]
    control["q"][4, 2] += 0.01
    with pytest.raises(ValueError, match="different joint"):
        control_check(source, control, reset)
    control["action"][3, 0] += 1
    with pytest.raises(AssertionError):
        control_check(source, control, reset)


def test_training_reads_the_new_observations_and_checks_the_commands(
    tmp_path, monkeypatch
):
    item = sample()
    # The original file deliberately has no recorded RGB or state.
    source = tmp_path / "source.h5"
    with h5py.File(source, "w"):
        pass
    q = np.stack([item["q"]] * 5)
    a = q + 2
    rgb = np.stack([item["rgb"]] * 5)
    monkeypatch.setattr(fitcheck, "read_joints", lambda f, k: {"action": a}[k])
    path = tmp_path / "expert.json"
    path.write_text(
        json.dumps(
            dict(
                mode="snapshot",
                variant="expert",
                success=True,
                task="t",
                source_demo="d",
                steps=5,
                rgb_sha256=digest(rgb[0]),
                q_sha256=digest(q[0]),
            )
        )
    )
    ep = {"path": source, "id": "d"}
    args = SimpleNamespace(task="t", trace=path, tail=True)
    np.savez(path.with_suffix(".npz"), q=q, rgb=rgb, action=a)
    for data, expected in zip(fitcheck.read_demo(args, ep), (rgb, q, a), strict=True):
        np.testing.assert_array_equal(data, expected)
    np.savez(path.with_suffix(".npz"), q=q, rgb=rgb, action=a + 1)
    with pytest.raises(ValueError, match="native-rate"):
        fitcheck.read_demo(args, ep)
    np.savez(path.with_suffix(".npz"), q=q, rgb=rgb + 1, action=a)
    with pytest.raises(ValueError, match="matched trace"):
        fitcheck.read_demo(args, ep)
