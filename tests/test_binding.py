"""A crossed task must require a new choice when only the initial view changes."""

import numpy as np
import pytest
import torch

from sgr.binding.data import schedule, split
from sgr.binding.model import BLOCKS, GROUP, VARIANTS, Binding, contrast, project
from sgr.binding.report import paired, rank_cases, reversals


def test_training_groups_respect_tick_task_and_holdout():
    episodes = [
        {
            "id": i,
            "start": i * 10,
            "task": str(i // 20),
            "n": 10,
            "text": [2 * i, 2 * i + 1],
        }
        for i in range(40)
    ]
    groups, val, words = split({"episodes": episodes})
    assert dict(val) == {"0": [190], "1": [390]}
    assert 38 not in words["0"] and 79 not in words["1"]
    for ids in schedule(groups, 17, 32).view(-1, GROUP):
        assert ids.unique().numel() == GROUP
        assert (ids % 10).unique().numel() == 1 and (ids // 200).unique().numel() == 1
        assert ((ids % 10) + BLOCKS < 10).all() and ((ids // 10) % 20 != 19).all()


def test_condition_matters_even_when_every_action_wins_once():
    truth = np.eye(4, dtype=bool)[None]
    arm = np.array([[1, 1, 2, 3]])
    cases = reversals(truth, arm)
    assert len(cases) == 6 and sum(row[-1] for row in cases) == 1
    assert rank_cases(cases, truth.astype(float))["both"] == 6
    fixed = np.broadcast_to(np.arange(4), truth.shape)
    assert rank_cases(cases, fixed)["rows_correct"] == 6
    assert rank_cases(cases, fixed)["both"] == 0
    assert rank_cases(cases, np.zeros_like(fixed))["ties"] == 12
    assert not reversals(np.ones_like(truth), arm)
    a, b = np.ones((2, 4), bool), np.zeros((2, 4), bool)
    delta = paired(a, b, ["identical_views", "identical_views"])
    assert delta["clusters"] == 1 and delta["wins"] == 8 and delta["losses"] == 0


def test_contrast_and_projection():
    z = torch.eye(GROUP)
    assert contrast(z, z) < contrast(z, z.roll(1, 0))
    x = torch.randn(2, 48, 24, 20)
    assert torch.equal(project(x)[:, :, :16], x[:, :, :16])
    assert project(x).shape == (2, 48, 18, 20)


@pytest.mark.parametrize("variant", VARIANTS)
def test_policy_is_causal_and_each_branch_receives_gradients(variant):
    net = Binding(variant)
    b = 32
    view = torch.randn(b, 48, 18, 20)
    args = view, torch.randn(b, 4096), torch.randn(b, 14)
    pred = net.policy(*args)[-1].detach()
    loss, _ = net(*args, torch.randn(b, 84), torch.randn_like(view))
    loss.backward()
    assert torch.equal(pred, net.policy(*args)[-1])
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()
    )
