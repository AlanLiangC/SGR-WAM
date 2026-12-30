"""The standard benchmark must never deserialize simulation state."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from sgr.feedback import RELEASE, scenes
from sgr.feedback.completion import Completion, deadline, segment, stalled
from sgr.feedback.native import Native, apertures, compare, eligible, starts
from sgr.feedback.tracking import fixed_reachable


def test_direct_setup_does_not_open_the_physics_archive(monkeypatch, tmp_path):
    rendered = np.arange(6, dtype=np.uint8)
    environment = SimpleNamespace(
        check_success=lambda: False, eval_success=False, take_action_cnt=0, step_lim=400
    )
    values = {
        k: np.array([i]) for i, k in enumerate(("camera", "poses", "q", "physics"))
    }
    expected = {k: scenes.sha(v.tobytes()) for k, v in values.items()}
    record = {"initial": expected, "rgb": "archived-view", "limit": 400}
    monkeypatch.setattr(scenes, "_prepare", lambda *args: (environment, record))
    monkeypatch.setattr(scenes, "physical", lambda *args: values)
    monkeypatch.setattr(scenes, "raw", lambda *args: rendered)
    observer = Mock(return_value=(rendered, None))
    monkeypatch.setattr(scenes, "observe", observer)
    for function in ("restore", "canonical"):
        monkeypatch.setattr(
            scenes, function, Mock(side_effect=AssertionError("Forbidden reset"))
        )
    env, scene = scenes.reopen_native(tmp_path)
    assert env is environment and scene["initial"] == expected
    assert (
        scene["rgb"] == scenes.sha(rendered.tobytes())
        and record["rgb"] == "archived-view"
    )
    assert observer.call_count == 2
    values["poses"][0] += 1
    with pytest.raises(ValueError):
        scenes.reopen_native(tmp_path)
    environment.take_action_cnt = 1
    with pytest.raises(RuntimeError):
        scenes.reopen_native(tmp_path)


def test_same_seed_arms_require_identical_pixels_and_control_when_unchanged():
    a = {
        "seed": 1,
        "instruction": "test",
        "limit": 10,
        "initial": {},
        "rgb": "raw",
        "applied": False,
        "success": True,
        "steps": 8,
        "commands": "x",
        "task": "test",
        "start": 1,
    }
    compare(a, a.copy())
    compare(a, dict(a, commands="y", applied=True))
    with pytest.raises(ValueError):
        compare(a, dict(a, rgb="stale", applied=True))
    with pytest.raises(ValueError):
        compare(a, dict(a, commands="y"))


def test_cohorts_use_16_different_starts_per_task():
    items = starts([str(i) for i in range(50)])
    assert len(items) == len({(r["task"], r["start"]) for _, r in items}) == 800
    assert [p.name for p, _ in items] == ["field"] * 200 + ["pursuit"] * 600


def test_wam_uses_the_observation_after_calibration():
    cfg = {"ratios": [2.7, 1.3], "min_ratio": 2.0, "max_support": 10.0}
    bias = np.full((24, 2), 0.015, dtype=np.float32)
    candidate = np.zeros((24, 14), np.float32)
    candidate[:, 2] = np.linspace(0.0, 0.3, 24)
    assert not eligible(candidate, 11.0, cfg)
    assert not eligible(np.roll(candidate, 7, axis=1), 5.0, cfg)
    assert eligible(candidate, 10.0, cfg)
    with pytest.raises(ValueError):
        eligible(candidate, np.nan, cfg)
    requests = []

    def request(msg):
        requests.append(msg)
        if isinstance(msg, str) or (isinstance(msg, dict) and "offset" in msg):
            return RELEASE
        if isinstance(msg, tuple):
            return np.ones((8, 14)), {"step": 24}
        if msg.get("anchor"):
            return {"support": 6.0}, np.zeros((96, 14))
        return candidate[None]

    policy = Native(request, "calibrated", cfg, bias)
    assert policy("Lift") == RELEASE
    raw = np.zeros((3, 20, 30, 3), np.uint8)
    q = np.zeros(14, np.float32)
    result = np.vstack([policy((raw, q))[0] for _ in range(3)])
    np.testing.assert_array_equal(result[:, 0], -bias[:, 0])
    np.testing.assert_array_equal(result[:, 1:], candidate[:, 1:])
    assert not candidate[:, 0].any()
    next_obs = (raw + 1, q + 0.1)
    _, event = policy(next_obs)
    assert event["step"] == 24 and requests[-1] is next_obs
    assert requests[-2] == {"prompt": "Lift", "offset": 24}


def test_width_comes_from_measured_joint_positions():
    entity = SimpleNamespace(
        get_qpos=lambda: np.array([0.02, 0.04]), get_active_joints=lambda: ["a", "b"]
    )
    arm = SimpleNamespace()
    for side in ("left", "right"):
        setattr(arm, side + "_entity", entity)
        setattr(arm, side + "_gripper_scale", (0.0, 0.05))
        setattr(arm, side + "_gripper", [("a", 1.0, 0.0), ("b", 1.0, 0.0)])
    np.testing.assert_allclose(apertures(arm), [0.6, 0.6])


def test_fixed_control_cannot_claim_a_nonexistent_trajectory(monkeypatch):
    import sgr.feedback.tracking as module

    monkeypatch.setattr(
        module,
        "intercept",
        Mock(
            side_effect=ValueError("No nearby solution for the requested translation")
        ),
    )
    assert not fixed_reachable(None, None)
    monkeypatch.setattr(module, "intercept", Mock(side_effect=ValueError("Other bug")))
    with pytest.raises(ValueError):
        fixed_reachable(None, None)


def test_phase_deadline_does_not_look_at_future_or_terminal_label():
    trajectory = np.zeros((264, 14))
    trajectory[24:100, 6] = 0.9
    assert segment(trajectory) == 100
    trajectory[:168, 0] = np.arange(168)
    assert deadline([100, 100, 100]) == 144
    assert stalled(trajectory[:239], 144) is None
    assert stalled(trajectory[:240], 144) == 240
    trajectory[240:, 1] = 10.0
    assert stalled(trajectory, 144) == 240
    with pytest.raises(ValueError):
        stalled(trajectory, 121)


def test_transfer_retains_gripper_mode_and_no_held_out_demos():
    agent = Completion.__new__(Completion)
    seq = np.zeros((10, 14), np.float32)
    seq[:, 0] = np.arange(10) * 0.01
    from sgr.feedback.support import coordinates

    agent.index = {"skill": [(n, seq, coordinates(seq)) for n in range(16)]}
    commands = np.zeros((72, 14), np.float32)
    commands[-1] = seq[4]
    plan = agent.plan("skill", commands)
    np.testing.assert_allclose(plan[-1], seq[-1], atol=1e-6)
    assert not plan[:, 6::7].any()
    commands[-1, 6] = 1.0
    assert agent.plan("skill", commands) is None


def test_one_repair_does_not_pause_wam_clock_or_rewrite_earlier_commands():
    from sgr.feedback.finish import Finish

    planner = SimpleNamespace(
        due={"lift": 72}, plan=Mock(return_value=np.ones((72, 14), np.float32) * 0.05)
    )
    observed = []

    def request(msg):
        if isinstance(msg, str) or (isinstance(msg, dict) and "offset" in msg):
            return RELEASE
        if isinstance(msg, dict):
            if msg.get("anchor"):
                return {"inferred": "lift", "support": 4.0}, np.zeros((96, 14))
            return np.zeros((1, 24, 14), np.float32)
        image, _q = msg
        t = int(image.flat[0])
        observed.append(t)
        return np.full((8, 14), t / 10000.0, np.float32), {
            "step": t,
            "retry": False,
            "latency_ms": 0.0,
            "proposed": t % 24 == 0,
        }

    agent = Finish(
        request,
        "full",
        planner,
        {"ratios": [2.5, 1.5], "min_ratio": 2.0, "max_support": 10.0},
        np.zeros((24, 2)),
    )
    assert agent("Lift") == RELEASE
    events = []
    for t in range(0, 240, 8):
        action, ev = agent(
            (np.full((3, 2, 2, 3), t, np.uint8), np.zeros(14, np.float32))
        )
        events.append(ev)
        np.testing.assert_allclose(
            action, 0.05 if 72 <= t < 144 else t / 10000.0 if t >= 24 else 0.0
        )
    assert [ev["step"] for ev in events if ev["retry"]] == [72]
    assert planner.plan.call_count == 1
    assert len(agent.images) == 2
    assert observed == list(range(24, 240, 8))


def test_reuse_is_only_allowed_when_the_actions_are_identical():
    from sgr.feedback.finish import forks

    record = {
        "anchor": {"inferred": "lift"},
        "commands": "x",
        "u": np.zeros((90, 14)),
        "applied": False,
    }
    bank = SimpleNamespace(due={"lift": 72})

    def run(a, b):
        return forks({"release": a, "calibrated": b}, bank)

    assert run(record, record) == {"full": ("full", 72), "retry": ("full", 72)}
    assert run(record, dict(record, applied=True, commands="y"))["retry"] == (
        "retry",
        72,
    )
    with pytest.raises(ValueError):
        run(record, dict(record, commands="z"))
    ended = dict(record, u=record["u"][:72])
    assert run(ended, ended) == {
        "full": ("calibrated", None),
        "retry": ("release", None),
    }


def test_exact_cluster_test_counts_shared_scenes_once():
    from sgr.binding.finish_report import exact

    d = np.array([[1], [1], [1], [1]])
    assert exact(d, ["a", "a", "b", "c"]) == 0.25
    assert exact(d, ["a", "b", "c", "d"]) == 0.125
    d[0] = -1
    assert exact(d, ["a", "a", "b", "c"]) == 0.5
    assert exact(d * 0, ["a", "a", "b", "c"]) == 1.0
