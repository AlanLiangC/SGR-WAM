"""Local tests without Isaac Sim. Use the existing benchmark runtime."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sgr.actor import ContactActor, ContactEncoder
from sgr.faults import Actuator
from sgr.motor import CAMERAS, Motor, load_motor
from sgr.policy import Policy, Weights, decide
from sgr.train import dataset, fit
from sgr.transfer import FirstLift
from sgr.world import OutcomeModel

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)


def observation():
    state = {}
    for hand in ("left", "right"):
        state[hand + "_arm_joint_state"] = np.zeros(6, dtype="f")
        state[hand + "_ee_joint_state"] = np.ones(1, dtype="f")
        state[hand + "_ee_pose"] = np.array([0, 0, 0.78, 1, 0, 0, 0], dtype="f")
    return {
        "vision": {name: {"color": np.full((480, 640, 3), 68, dtype=np.uint8)} for name in CAMERAS},
        "state": state,
    }


class Scores:
    def __init__(self, response):
        self.events = iter(response)
        self.seen = []

    def predict(self, rgb):
        self.seen.append(rgb.copy())
        return next(self.events)


@pytest.fixture(scope="module")
def decoder():
    return load_motor(ROOT / "checkpoints/collector")


def at_check(decoder, outputs, mode="world"):
    model = Scores(outputs)
    agent = Policy(Weights(decoder, model), mode)
    agent.last = np.full(14, 0.1, dtype="f")
    agent.motor.memory[0, :8] = torch.tensor([104, 0.28, -0.12, 0.02, 0.35, -0.17, 0.08, 1])
    agent.step = 104
    return agent, model


def test_decide():
    assert decide(0.50, 0.99) == "carry"
    assert decide(0.49, 0.50) == "retry"
    assert decide(0.49, 0.49) == "hold"
    assert decide(0.49, 0.99, used=True) == "hold"
    assert decide(0.51, 0.99, used=True) == "carry"


def test_single_recovery_and_scene_isolation(decoder):
    ob = observation()
    ob["vision"]["cam_right_wrist"]["color"][:] = [1, 3, 4]
    guarded, scores = at_check(decoder, [(0.01, 0.84), (0.09, 0.99)])
    blind, _ = at_check(decoder, [(0.01, 0.84)], "open")
    guarded.act(ob)
    blind.act(ob)
    assert guarded.motor.retried and not blind.motor.retried
    assert guarded.decisions[0]["decision"] == "retry"
    assert blind.decisions[0]["decision"] == "carry"
    assert np.array_equal(scores.seen[0][0, 0], [1, 3, 4])
    assert scores.seen[0].shape == (256, 256, 3)
    for _ in range(60):
        previous = guarded.last.copy()
        u = guarded.act(ob)
        if guarded.hold is not None:
            np.testing.assert_array_equal(previous, u)
    assert len(scores.seen) == 2
    assert guarded.decisions[1]["decision"] == "hold"
    guarded.reset()
    assert guarded.step == 0 and guarded.hold is None and not guarded.motor.retried
    assert not guarded.decisions
    assert blind.step == 105


def test_nonfinite_outcome_rejected(decoder):
    policy, _ = at_check(decoder, [(np.nan, 0.8)])
    with pytest.raises(ValueError):
        policy.act(observation())


@pytest.mark.parametrize("fault", ["delay", "shallow", "slip", "none"])
@pytest.mark.parametrize("hand,boundary", [(0, 98), (1, 104)])
def test_first_approach_only(fault, hand, boundary):
    actuator = Actuator(fault)
    edited = []
    for k in range(180):
        action = np.full(14, k, dtype="f")
        modified = actuator.apply(action.copy(), k, boundary, hand).reshape(2, 7)
        np.testing.assert_array_equal(modified[1 - hand], action.reshape(2, 7)[1 - hand])
        if np.any(action != modified.ravel()):
            edited.append(k)
            if fault == "shallow":
                assert (modified[hand, :6] == 63).all() and modified[hand, -1] == k
            else:
                assert (modified[hand, :6] == k).all() and modified[hand, -1] == pytest.approx(0.55)
    assert (
        edited
        == dict(
            delay=list(range(74, boundary - 4)),
            shallow=list(range(64, boundary)),
            slip=list(range(boundary - 9, boundary - 2)),
            none=[],
        )[fault]
    )


def test_actor_projection_and_loss():
    torch.manual_seed(24)
    actor = ContactActor()
    x = torch.randint(256, (2, 144, 544, 3), dtype=torch.uint8)
    goal = torch.tensor([[[0.2, -0.12, 0.1], [-0.32, -0.15, 0.03]]] * 2)
    loss = actor.loss(x, goal)
    loss.backward()
    assert 0 < loss.item() < 20
    assert actor.net[-1].weight.grad.abs().sum() > 0
    assert actor(x).shape == goal.shape
    assert ContactEncoder(actor)(torch.ones(2, 480, 640, 3)).shape == (2, 7)


def test_contact_view_uses_step_18(decoder):
    motor = Motor(decoder)
    ob = observation()
    for _ in range(18):
        motor.act(ob)
        assert motor.memory[0, 7] == 0
    assert motor.memory[0, 26] == 1
    motor.act(ob)
    assert motor.memory[0, 7] == 1
    assert torch.isfinite(motor.memory).all()


def test_training_uses_executed_action_only():
    d = SimpleNamespace(action=np.array([0, 0]), label=np.array([True, False]))
    head = fit(torch.tensor([[1.0], [-1.0]]), d, np.array([True, True]), 50)
    assert head.weight[0] > 0
    assert head.weight[1] == 0 and head.bias[1] == 0


def test_label_and_group_split(tmp_path):
    images = np.zeros((2, 256, 256, 3), np.uint8)
    np.savez(tmp_path / "demo.npz", id=np.array([3, 4]), first0=images, first0_q=np.zeros((2, 12), "f"))
    for i in range(12, 20):
        coin = np.zeros((166, 3))
        coin[98, 2] = 0.024 if i % 4 < 2 else 0
        coin[158, 2] = 0.09 if i % 2 else 0
        coin[159, 2] = 0.09
        np.savez(
            tmp_path / f"trial_{i:06d}.npz",
            first0=images[0],
            first0_q=np.zeros(12, "f"),
            at=98,
            coin=coin,
            choice=i % 2,
            fault=i % 4 >= 2,
        )
    d = dataset(tmp_path / "demo.npz", tmp_path)
    assert d.validation.tolist() == [False, True] + [False] * 4 + [True] * 4
    assert d.held[2:].tolist() == [True, True, False, False] * 2
    assert d.label[2:].tolist() == [False, True] * 4
    with pytest.raises(ValueError, match="Repeated"):
        dataset(tmp_path / "demo.npz", tmp_path, tmp_path)


def test_visual_readout_has_no_proprioception_path():
    net = OutcomeModel().eval()
    rgb = np.full((256, 256, 3), 40, dtype=np.uint8)
    changed = rgb.copy()
    changed[:60] = 240
    np.testing.assert_array_equal(net.predict(rgb), net.predict(changed))
    assert sum(p.numel() for p in net.parameters() if p.requires_grad) == 2050


def test_fastwam_guard_drops_buffer_after_first_lift(decoder):
    obs = observation()
    scores = Scores([(0.01, 0.01), (0.8, 0.3)])
    m = FirstLift(Weights(decoder, scores), True)
    cmd = {k: v.copy() for k, v in obs["state"].items() if k.endswith("joint_state")}
    cmd["right_ee_joint_state"][:] = 0.1
    m.observe(obs)
    m.act(obs, cmd)
    m.observe(obs)
    m.act(obs, cmd)
    obs["state"]["right_ee_pose"][2] += 0.028
    m.observe(obs)
    assert m.switched and m.event["step"] == 2
    for _ in range(100):
        m.act(obs, None)
        m.observe(obs)
    assert len(m.sgr.decisions) == 1
    assert m.sgr.decisions[0]["decision"] == "carry"
    assert m.sgr.decisions[0]["attempt"] == 2
