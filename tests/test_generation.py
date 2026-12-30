"""Checks for motion decoding, the frozen-controller boundary, and holdout isolation."""

import numpy as np
import pytest
import torch

from sgr.binding.generate import average, interpolate
from sgr.binding.model import command_contrast
from sgr.binding.outcomes import errors
from sgr.feedback.generation import continuation


def test_alignment_reaches_physical_decoder_and_respects_pairing():
    target = torch.eye(16)
    near = target.clone().requires_grad_()
    far = target.roll(1, 0).requires_grad_()
    assert command_contrast(near, target) < command_contrast(far, target)
    command_contrast(far, target).backward()
    assert torch.isfinite(far.grad).all() and far.grad.abs().sum() > 0
    perm = torch.arange(15, -1, -1)
    torch.testing.assert_close(
        command_contrast(far[perm], target[perm]), command_contrast(far, target)
    )


def test_motion_is_interpolated_once_and_contains_all_six_knots():
    q = torch.randn(4, 14)
    path = torch.randn(4, 6, 14)
    cmd = interpolate(q, path)
    assert cmd.shape == (4, 48, 14)
    torch.testing.assert_close(cmd[:, 7::8], path)
    torch.testing.assert_close(cmd[:, 0], q + (path[:, 0] - q) / 8)
    torch.testing.assert_close(cmd[:, 8], path[:, 0] + (path[:, 1] - path[:, 0]) / 8)


def test_dictionary_is_permutation_invariant_and_values_are_convex():
    scores = torch.tensor([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
    demos = torch.tensor([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])
    out = average(scores, demos, 0.1)
    torch.testing.assert_close(out[0], demos.mean(0))
    assert (out <= demos.max(0).values).all()
    torch.testing.assert_close(out, average(scores.flip(1), demos.flip(0), 0.1))


def test_handoff_commits_only_prefix_then_resumes_at_native_clock():
    seen = []

    def send(msg):
        seen.append(msg)
        return "server"

    assert continuation(send, None) is send
    prefix = np.arange(48 * 14, dtype=np.float32).reshape(48, 14)
    with pytest.raises(ValueError):
        continuation(send, prefix[:-1])
    go = continuation(send, prefix)
    assert go("move") == "server"
    for step in range(0, 48, 8):
        block, event = go(step)
        assert event["generated"] and event["step"] == step and not event["proposed"]
        np.testing.assert_array_equal(block, prefix[step : step + 8])
    assert seen == [{"prompt": "move", "offset": 48}]
    assert go(48) == "server" and seen[-1] == 48


def test_hand_error_uses_worse_arm_and_does_not_use_future_commands():
    def hands(x):
        return x.reshape(2, 7)[:, :3]

    commands = np.zeros((64, 14))
    commands[47, 0] = 0.01
    commands[47, 7] = 0.04
    commands[48:] = 900.0
    target = np.zeros((48, 14))
    assert errors(hands, commands, target, hands(target[-1]))["hand_cm"] == 4.0
    assert errors(hands, commands[:40], target, hands(target[-1]))["hand_cm"] == 0.0


def test_replanning_uses_absolute_targets_and_live_start():
    from sgr.binding.refresh import blend

    q = torch.full((1, 14), 2.0)
    targets = torch.stack((torch.zeros(3, 14), torch.ones(3, 14)))
    cmd, size = blend(q, torch.zeros(1, 2), targets, 0.032)
    assert cmd.shape == (1, 24, 14)
    torch.testing.assert_close(size, torch.tensor([2.0]))
    torch.testing.assert_close(cmd[:, 0], q + (0.5 - q) / 8)
    torch.testing.assert_close(cmd[:, 7::8], torch.full((1, 3, 14), 0.5))


@pytest.mark.parametrize(
    "tag,expected,handoff",
    [("early", 24, 24), ("stale", 0, 24), ("refresh", 24, 48), ("held", 0, 48)],
)
def test_one_intervention_only_and_no_change_to_joints(tag, expected, handoff):
    from sgr.feedback.replan import continuation as replan

    seen = []
    prefix = np.arange(24 * 14, dtype=np.float32).reshape(24, 14)

    def request(x):
        seen.append(x)
        if isinstance(x, dict):
            if "prompt" in x:
                return "base"
            return -prefix, 10.0
        return np.zeros((8, 14)), {"step": int(x[1][0])}

    act = replan(request, prefix, "task", tag, "source")
    assert act("pick") == "base"
    assert seen == [{"prompt": "pick", "offset": handoff}]
    rgb = np.zeros((3, 2, 2, 3), np.uint8)
    for step in range(0, 57, 8):
        rgb.fill(step)
        cmd, event = act((rgb, np.full(14, step)))
        assert event["step"] == step
        if step < 24:
            np.testing.assert_array_equal(cmd, prefix[step : step + 8])
            assert len(seen) == 1
        elif step == 24:
            msg = seen[1]
            img, state = (msg["rgb"], msg["q"]) if handoff == 48 else msg
            assert (img == expected).all() and (state == 24).all()
            assert ("effective_demos" in event) == (handoff == 48)
        elif step >= handoff:
            assert (seen[-1][0] == step).all() and "input_rgb" not in event
        else:
            assert len(seen) == 2
            np.testing.assert_array_equal(cmd, -prefix[step - 24 : step - 16])
