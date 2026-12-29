"""Checks for native ALOHA trajectories and paired intervention supervision."""

import numpy as np
import pytest
import torch

from sgr.data import Cache
from sgr.robotwin.dataset import windows
from sgr.robotwin.index import events
from sgr.robotwin.recovery import closing
from sgr.robotwin.reset_data import load_case


def test_aloha_windows_keep_action_zero_and_last_start():
    rgb = np.zeros((6, 3, 144, 192, 3), np.uint8)
    a = np.arange(84, dtype=np.float32).reshape(6, 14)
    q = np.vstack((np.zeros((1, 14)), a[:-1]))
    rows = windows(rgb, q, a)
    np.testing.assert_array_equal(rows["q"], q)
    np.testing.assert_array_equal(rows["action"][:, 0], a)
    np.testing.assert_array_equal(rows["action"][-1], np.tile(a[-1], (24, 1)))
    with pytest.raises(ValueError):
        windows(rgb[:-1], q, a)


def test_partial_close_is_not_lift_evidence():
    q = np.ones((12, 14), np.float32)
    q[:, 6::7] = np.array([1.0, 0.8, 0.5, 0.5, 0.5, 0.4, 0.25, 0.1, 0, 0, 0, 0])[
        :, None
    ]
    # The target at t=4 is the first command to decrease the aperture at t=5.
    assert events(q) == [[4, "closing"]]
    assert events(q, np.zeros((12, 1))) == [[4, "closing"]]
    dz = np.zeros((12, 1))
    dz[10:] = 0.03
    assert events(q, dz) == [[4, "closing"], [10, "lift"]]
    start, end, cols = closing(q)
    assert (start, end) == (4, 8)
    assert cols.tolist() == [6, 13]


def test_unmeasured_outcome_does_not_create_negative_lift_labels():
    cache = Cache.__new__(Cache)
    cache.groups = [torch.tensor([0])]
    cache.measured = cache.recovery = torch.tensor([1])
    cache.lift_only = False
    cache.info = torch.zeros(2, 14 * 25 + 6)
    cache.info[:, -6:] = torch.tensor([[0, 1, 1, 1, 0, 0], [0, 2, 2, 1, 1, 1]])
    cache.features = torch.zeros(2, 2)
    cache.gather = lambda x, ids: x[ids]
    cache.proxy_mask = torch.tensor([True, False])
    labels = cache.sample(120)[-1]
    assert torch.equal(
        labels[:100, 1:4], torch.tensor([[0.0, 1.0, 1.0]]).expand(100, -1)
    )
    assert torch.equal(labels[100:, 1:4], torch.ones(20, 3))


def test_retry_needs_failed_continuation_and_a_measured_lift(tmp_path):
    dz = np.array([[0.0], [0.01], [0.04]])
    np.savez(
        tmp_path / "miss_retry.npz",
        rgb=np.zeros((3, 1)),
        q=np.zeros((3, 14)),
        action=np.ones((5, 14)),
        times=[0, 4, 5],
        dz=dz,
    )
    row = dict(steps=5, success=True, teacher=True, terminal_dz=0.04)
    *_, info, verified = load_case(tmp_path, "miss_retry", row, 0, False)
    assert not verified and not info[:, 3].any()
    np.testing.assert_array_equal(info[:, 1:3], [[1, 1], [1, 2], [2, 2]])
    *_, info, verified = load_case(tmp_path, "miss_retry", row, 0, True)
    assert verified and info[:, 3].tolist() == [1, 1, 0]
    with pytest.raises(ValueError, match="retry"):
        load_case(tmp_path, "miss_retry", row | dict(success=False), 0, True)


def test_matched_actions_appear_in_pairs_without_changing_batch_size():
    cache = Cache.__new__(Cache)
    cache.groups = [torch.tensor([0])]
    cache.measured = cache.recovery = torch.tensor([2])
    cache.pairs = torch.tensor([[1, 2]])
    cache.proxy_mask = None
    cache.lift_only = False
    cache.info = torch.zeros(3, 14 * 25 + 6)
    cache.info[:, -6:] = torch.tensor(
        [[0, 0, 0, 1, 0, 0], [0, 2, 2, 1, 1, 1], [0, 1, 1, 1, 1, 2]]
    )
    cache.features = torch.arange(3)
    cache.gather = lambda x, ids: x[ids]
    x, _, _, _, labels = cache.sample(128)
    assert x.shape == (128,)
    assert x[108:118].tolist() == [1, 2] * 5
    assert torch.equal(labels[108:118, 4:], torch.ones(10, 2))


def test_only_recoverable_misses_count():
    from sgr.robotwin.report import probe_summary

    model = {"test": {"config": {"threshold": 0.55}}}
    scored = {
        "normal": {"success": True, "first_gripper_commands": [0.0, 0.0]},
        "miss": {"success": False, "first_gripper_commands": [1.0, 1.0]},
        "normal_lift_p": 0.9,
        "miss_lift_p": 0.4,
    }
    data = [
        {"eligible": True, "test": scored},
        {"eligible": False, "test": scored | {"miss": {"success": True}}},
    ]
    summary = probe_summary(data, model, True)
    assert (summary["eligible"], summary["episodes"]) == (1, 2)
    assert summary["test"] == dict(
        normal=1, miss=0, correct_pairs=1, open_only_after_miss=1
    )


def test_contact_filter_restored_on_interrupted_prefix():
    from types import SimpleNamespace
    from sgr.robotwin.recovery import slip

    class Shape:
        def __init__(self):
            self.groups = [1, 2, 3, 4]

        def get_collision_groups(self):
            return self.groups

        def set_collision_groups(self, groups):
            self.groups = groups

    class Arm:
        def get_links(self):
            return [SimpleNamespace(get_collision_shapes=lambda: [shape])]

    def stop(cmd, action_type):
        assert shape.groups == [0, 0, 3, 4]
        raise RuntimeError("stopped")

    shape, arm = Shape(), Arm()
    sim = SimpleNamespace(
        robot=SimpleNamespace(left_entity=arm, right_entity=arm), take_action=stop
    )
    with pytest.raises(RuntimeError, match="stopped"):
        slip(sim, [0])
    assert shape.groups == [1, 2, 3, 4]
