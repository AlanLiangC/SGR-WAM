"""An overfit check must preserve the split, window alignment and denominator."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sgr.data import training_example
from sgr.fit_report import summary
from sgr.fitcheck import isolate
from sgr.simulation.fitcheck import scene_for


def test_train_only():
    ep = dict(task="t", id="episode_0000008", source="demo", split="val")
    with pytest.raises(ValueError):
        training_example({"episodes": [ep]}, "t", 8)
    ep["split"] = "train"
    assert training_example({"episodes": [ep]}, "t", 8) == ep


def test_scope_and_last_target():
    n = 27
    current = dict(size=n - 23, events=[[2, "contact"]], text=0)
    episodes = [dict(size=7), current, dict(size=13)]
    net = SimpleNamespace(
        mean=torch.zeros(1),
        cfg=SimpleNamespace(period=4, horizon=24),
        visual_tokens=lambda x: x,
    )
    cache = SimpleNamespace()
    q = np.arange(n * 14, dtype=np.float32).reshape(n, 14)
    demo = (np.zeros((n, 1)), q, q + 10)
    isolate(
        cache, net, episodes, current, demo, SimpleNamespace(trace=None, tail=False)
    )
    assert cache.groups[0].tolist() == list(range(7, 11))
    isolate(cache, net, episodes, current, demo, SimpleNamespace(trace=None, tail=True))
    assert cache.groups[0].tolist() == list(range(n))
    assert cache.info[-1, -1] == n - 1
    action = cache.info[:, 14:-6].reshape(n, 24, 14).numpy()
    np.testing.assert_array_equal(action[:, 0], q + 10)
    np.testing.assert_array_equal(action[-1], np.tile(q[-1] + 10, (24, 1)))
    assert cache.info[0, -5:-3].tolist() == [0, 1]


def test_fixture_changes_only_declared_fields():
    card = dict(label="num1", category_idx=9, default_pos=[1.0, 2.0, 3.0])
    scene = dict(Geometry=dict(number_card=[card]))
    args = SimpleNamespace(task="press_by_number", demo=92, seed=0, start=0)
    assert scene_for(args, scene)["Geometry"]["number_card"] == [
        dict(label="num1", category_idx=1, default_pos=[1.0, 2.0, 3.0])
    ]
    with pytest.raises(ValueError):
        scene_for(args, {})


def test_no_credit_for_failed_controls_or_missing_variants():
    items = [
        dict(eligible=False, cases={"single": dict(success=True)}),
        dict(eligible=True, cases={"single": dict(success=False)}),
    ]
    totals = summary(items)
    assert totals["single"] == dict(success=0, episodes=1)
    assert totals["tail"] == dict(success=0, episodes=0)
