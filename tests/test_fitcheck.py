"""An overfit check must preserve the split, window alignment and denominator."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sgr.data import training_example
from sgr.fit_report import summary, verify_playback
from sgr.fitcheck import isolate
from sgr.simulation.fitcheck import recorded_commands, scene_for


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


def test_recorded_stream_never_substitutes_the_expert(tmp_path):
    actual = np.ones((6, 14), np.float32)
    pred = actual * 0.5
    (tmp_path / "policy.json").write_text(
        json.dumps(dict(fit_demo=["task", "demo"], weights_sha256="digest"))
    )
    (tmp_path / "check.json").write_text(
        json.dumps(
            dict(options=dict(trace=None), checkpoint="digest", after=dict(mae=0.5))
        )
    )
    np.savez(tmp_path / "after.npz", action=pred, target=actual, q=actual)
    commands, _ = recorded_commands(tmp_path, "task", "demo", actual, actual)
    np.testing.assert_array_equal(commands, pred)
    verify_playback(commands[:4], pred, 4)
    verify_playback(np.vstack((commands, commands[-1])), pred, 7)
    with pytest.raises(ValueError):
        verify_playback(np.vstack((commands, actual[-1])), pred, 7)
    with pytest.raises(ValueError):
        recorded_commands(tmp_path, "task", "demo", actual, actual * 2)
