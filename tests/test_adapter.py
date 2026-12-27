"""Real SGR adapter, native XPolicyLab observations and a controlled chunk provider."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from XPolicyLab.policy.SGR_WAM.model import Model
from XPolicyLab.utils.process_data import get_action_dim
from sgr.motor import ARMS, CAMERAS
from sgr.transfer import flatten
from web.sgr_transfer import Transfer

CFG = dict(
    bench_name="RoboDojo",
    task_name="deposit_coin",
    ckpt_name="coin",
    env_cfg_type="arx_x5",
    action_type="joint",
    seed=0,
)


def observation(index):
    state = {}
    for name in ARMS:
        state[name + "_arm_joint_state"] = np.full(6, index / 20, dtype="f")
        state[name + "_ee_joint_state"] = np.ones(1, dtype="f")
        state[name + "_ee_pose"] = np.array([0, 0, 0.78, 1, 0, 0, 0], dtype="f")
    return dict(
        env_idx=index,
        state=state,
        vision={
            k: dict(color=np.full((480, 640, 3), 80, dtype=np.uint8)) for k in CAMERAS
        },
    )


def test_batch_slots_and_reset():
    model = Model(CFG)
    assert model.checkpoint == Path(__file__).resolve().parents[1] / "checkpoints/coin"
    with pytest.raises(RuntimeError):
        model.get_action_batch()
    a, b = observation(4), observation(12)
    model.update_obs_batch([b, a])
    aa, ab = model.get_action_batch([4, 12])
    assert len(aa) == len(ab) == 1
    assert flatten(ab[0]).shape == (get_action_dim("arx_x5", "joint"),)
    assert not np.array_equal(flatten(aa[0]), flatten(ab[0]))
    model.update_obs_batch([b])
    model.get_action_batch()
    assert model.agents[4].step == 1 and model.agents[12].step == 2
    assert model.agents[4].motor.memory is not model.agents[12].motor.memory
    with pytest.raises(ValueError):
        model.get_action_batch([2])
    model.update_obs_batch([a, b])
    with pytest.raises(ValueError):
        model.get_action_batch([4, 4])
    model.reset()
    assert not model.agents and model.episode == 1
    with pytest.raises(RuntimeError):
        model.get_action()
    model.update_obs(a)
    assert model.episode == 1
    np.testing.assert_array_equal(flatten(model.get_action()[0]), flatten(aa[0]))
    assert model.episode == 2


def test_invalid_model_configuration():
    for cfg in (
        dict(env_cfg_type="not_arx"),
        dict(task_name="stack_bowls"),
        dict(action_type="ee"),
    ):
        with pytest.raises(ValueError):
            Model(CFG | cfg)


class Chunks:
    def __init__(self, config):
        self.reset()

    def reset(self):
        self.calls = 0
        self.obs = None

    def update_obs(self, obs):
        self.obs = obs

    def get_action(self):
        self.calls += 1
        cmd = {
            k: x.copy()
            for k, x in self.obs["state"].items()
            if k.endswith("_joint_state")
        }
        cmd["left_ee_joint_state"][0] = 0.0
        return [cmd] * 24


@pytest.mark.parametrize("decision,switched", [("world", True), ("open", False)])
def test_web_switch_clears_only_the_intervened_buffer(
    decision, switched, tmp_path, monkeypatch
):
    monkeypatch.setenv("EVAL_WEB_DIR", str(tmp_path))
    with patch("XPolicyLab.policy.FastWAM.model.Model", Chunks):
        policy = Transfer(dict(CFG, fastwam={}, decision=decision))
    monkeypatch.setattr(policy.model.world, "predict", lambda x: (0.01, 0.01))
    obs = observation(2)
    for j in range(25):
        if j == 2:
            obs["state"]["left_ee_pose"][2] += 0.026
        policy.update_obs(obs)
        assert len(policy.get_action()) == 1
    assert policy.agents[0].switched == switched
    assert policy.reference.calls == (1 if switched else 2)
    assert len(policy.chunks[0]) == (0 if switched else 23)
    log = json.loads((tmp_path / "decisions.json").read_text())
    assert len(log) == 1 and log[0]["decision"] == ("rescan" if switched else "carry")
    assert log[0]["episode"] == 1 and log[0]["step"] == 2 and "retry" not in log[0]
    policy.reset()
    assert not policy.chunks and not policy.agents and policy.reference.calls == 0


@pytest.mark.parametrize("trigger", [2, 24, 25])
@pytest.mark.parametrize("score", [0.25, 0.5])
def test_refresh_keeps_original_actor_and_resumes_chunks(
    trigger, score, tmp_path, monkeypatch
):
    monkeypatch.setenv("EVAL_WEB_DIR", str(tmp_path))
    with patch("XPolicyLab.policy.FastWAM.model.Model", Chunks):
        policy = Transfer(dict(CFG, fastwam={}, decision="refresh"))
    monkeypatch.setattr(policy.model.world, "predict", lambda x: (score, 0.9))
    obs = observation(1)
    times = []
    for step in range(82):
        if step == trigger:
            obs["state"]["left_ee_pose"][2] += 0.026
        policy.update_obs(obs)
        before = policy.reference.calls
        policy.get_action()
        if policy.reference.calls > before:
            times.append(step)
    (record,) = json.loads((tmp_path / "decisions.json").read_text())
    assert record["step"] == trigger and not policy.agents[0].switched
    if score < 0.5:
        assert record["decision"] == "refresh"
        assert record["discarded"] == (-trigger) % 24
        assert times == list(range(0, trigger, 24)) + list(range(trigger, 82, 24))
    else:
        assert record["decision"] == "carry" and "discarded" not in record
        assert times == list(range(0, 82, 24))
