"""CPU checks for measured outcomes, interventions and experiment boundaries."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sgr.general.diagnose import paired
from sgr.general.feature_cache import corrections, MixedTargets
from sgr.general.report import observed_progress
from sgr.general.replay import alternatives, fixture
from sgr.general.rollout import outcome
from sgr.general.sim import jobs_for


@pytest.mark.parametrize(
    "task,change,want",
    [
        ("push_T", 0.011, 1),
        ("push_T", -0.05, 0),
        ("push_T", 0.008, 0),
        ("stack_blocks", 0.029, 0),
        ("insert_tubes", 0.04, 1),
        ("deposit_coin", 0.045, 1),
    ],
)
def test_physical_event_with_censoring(task, change, want):
    v = np.array([-1.0, 0.0, 0.0, 0.0, 0.78])
    after = v.copy()
    after[-1] += change
    assert outcome(v, after, "progress", complete=True, task=task) == want
    assert outcome(v, after, "progress", complete=False, task=task) == -1
    after[0] += 1
    assert outcome(v, after, "progress", complete=False, task=task) == 1


def test_report_disjoint_windows():
    def measurement(i):
        return [-1, 0, 0, 0, 0.78 + i * 0.01]

    events = [
        dict(executed=6, before=measurement(i), after=measurement(i + 1))
        for i in range(7)
    ]
    assert (
        observed_progress(dict(horizon=24, task="deposit_coin", decisions=events)) == 1
    )
    assert (
        outcome(
            np.array([-2, 0, 0, 0]),
            np.array([-2, 0, 0, 0]),
            "progress",
            complete=True,
            task="press_by_number",
        )
        == 0
    )


def test_controlled_actions_do_not_change_source_or_second_arm():
    action = np.ones((100, 14), dtype=np.float32)
    action[30:, 6] = 0
    original = action.copy()
    clean, options = alternatives(action, 0, 30, 34, 43, 52, miss=False)
    missed, alt = alternatives(action, 0, 30, 34, 43, 52, miss=True)
    np.testing.assert_array_equal(action, original)
    np.testing.assert_array_equal(alt, options)
    np.testing.assert_array_equal(clean[:, 7:], missed[:, 7:])
    assert missed[-1, 6] == 1 and clean[-1, 6] == 0
    assert options.shape == (2, 24, 14) and options[1, 0, 6] == 1
    scene = {"Rigid": {"test_tube": [{"default_pos": [0.25, -0.2, 0.778]}]}}
    v = fixture(scene, "insert_tubes", np.array([0.25, -0.10]), 0.0)
    assert v["Rigid"]["test_tube"][0]["default_pos"][1] == pytest.approx(-0.185)
    assert scene["Rigid"]["test_tube"][0]["default_pos"][1] == -0.2


def test_probe_requires_matched_arms():
    args = SimpleNamespace(
        replay="data",
        start=4,
        count=4,
        task="insert_tubes",
        recovery=True,
        selector="model",
        with_policy=True,
    )
    jobs = jobs_for(args)
    assert len(set(jobs)) == 32
    assert {m for _, m, _ in jobs} == {
        a + "_" + b
        for a in ("normal", "miss")
        for b in ("first", "guided", "continue", "rank")
    }
    x = paired(
        {
            ("a", 1): {"match": (1, 0.5), "offset": (0, 0.5)},
            ("a", 2): {"match": (0, 0.1), "offset": (1, 0.9)},
            ("b", 1): {"match": (0, 0.8), "offset": (0, 0.2)},
        },
        "offset",
    )
    assert x["n"] == 2 and x["sources"] == 1 and x["accuracy"] == 0.75


def test_known_corrections_only():
    dataset = SimpleNamespace(
        refs=[(0, 0), (1, 0), (1, 1)],
        tasks=["x"] * 3,
        meta={
            "episodes": [
                {"source": "demo", "observed": [0]},
                {"source": "rollout", "observed": [1]},
            ]
        },
    )
    assert corrections(dataset).refs == [(1, 1)]
    targets = MixedTargets(
        SimpleNamespace(draw=torch.zeros), SimpleNamespace(draw=torch.ones), 1 / 64
    )
    assert targets.draw(256).sum().item() == 4
    with pytest.raises(ValueError):
        targets.draw(1)
