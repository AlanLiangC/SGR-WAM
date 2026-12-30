"""The intervention is invisible to the controller. Both sides need a real matched control."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sgr.feedback import RELEASE, manifest_hash, stair
from sgr.feedback.alignment import Goals
from sgr.feedback.contact import (
    ContactMemory,
    Progress,
    Pulse,
    StuckOpen,
    commit_length,
)
from sgr.feedback.data import fold, outcomes, validate, verified
from sgr.feedback.evaluate import complete, pending, work
from sgr.feedback.evidence import (
    check_events,
    check_intervention,
    disrupted,
    intervention_summary,
)
from sgr.feedback.harvest import advance_grasp, offset_grasp, propose, shallow_grasp
from sgr.feedback.language import pooled
from sgr.feedback.model import ContactWAM, outcome_loss
from sgr.feedback.reactive import decide
from sgr.feedback.report import grade, register, registered, sign_test, stats
from sgr.feedback.rolling_data import commands, partition
from sgr.feedback.scenes import CONFIG
from sgr.feedback.variant import variant
from sgr.large.prepare import windows
from sgr.react import warm_start


def test_memory_is_causal_and_retains_one_open_pose():
    memory = ContactMemory()
    q = np.ones((60, 14), np.float32)
    q[:, 0] = np.arange(60)
    q[32:55, 6] = 0
    for a in q[:32]:
        memory.observe(a)
    assert memory.reference is None
    for a in q[32:40]:
        memory.observe(a)
    assert memory.age == 8
    np.testing.assert_array_equal(memory.reference, q[8])
    q[8, 0] = -999
    assert memory.reference[0] == 8
    corrective = propose(q[40], memory.reference, np.array([True, False]))
    np.testing.assert_array_equal(corrective[-1], memory.reference)
    assert corrective.shape == (24, 14) and corrective[0, 6] == 1
    memory.observe(q[-1])
    assert memory.reference is None and memory.age == 0


def test_pooled_rollouts_share_a_lock_and_only_delay_the_test_split(
    tmp_path, monkeypatch
):
    from sgr.feedback import evaluate

    def jobs(split):
        return [{"split": split, "task": "move", "start": s} for s in (100, 200)]

    for split in ("clean", "test"):
        for j in jobs(split):
            dest = evaluate.location(tmp_path, j)
            dest.mkdir(parents=True)
            (dest / "scene.json").write_text(json.dumps(j))
    monkeypatch.setattr(evaluate, "cohort", jobs)
    args = SimpleNamespace(
        split=["test", "clean"],
        offset=0,
        count=None,
        shard=0,
        world=2,
        branches=["normal"],
        test_delay=True,
        pooled=True,
        root=tmp_path,
        model=None,
        tag="release",
    )
    queue = list(work(args))
    assert len(queue) == 6 and sum(b == "delay" for j, b in queue) == 2
    assert not any(b == "delay" and j["split"] == "clean" for j, b in queue)
    first, second = pending(args), pending(args)
    a, b = next(first), next(second)
    assert a[0] != b[0] and a[3] == "normal" and b[3] == "delay"
    first.close()
    assert next(pending(args))[0] == a[0]
    second.close()


class Shape:
    def __init__(self):
        self.groups = [9, 8, 7, 6]

    def set_collision_groups(self, groups):
        self.groups = groups

    def get_collision_groups(self):
        return self.groups

    def get_links(self):
        return [self]

    def get_collision_shapes(self):
        return [self]


def test_contact_filter_restored_for_completed_and_interrupted_pulses():
    for n in (5, 16, 87):
        arms = [Shape(), Shape()]
        env = SimpleNamespace(
            robot=SimpleNamespace(left_entity=arms[0], right_entity=arms[1])
        )
        pulse = Pulse()
        for t in range(n):
            pulse.before(env, t, np.zeros(14))
            for shape in arms:
                assert shape.groups == ([0, 0, 7, 6] if t < 16 else [9, 8, 7, 6])
            pulse.after(t)
        pulse.restore(n)
        assert (pulse.start, pulse.stop) == (0, min(n, 16))
        assert all(a.groups == [9, 8, 7, 6] for a in arms)


def test_heldout_delay_affects_only_requested_jaw_and_keeps_original_commands():
    delay = StuckOpen()
    q = np.ones((48, 14), np.float32)
    q[5:, 13] = 0
    out = np.stack([delay.apply(i, cmd) for i, cmd in enumerate(q)])
    assert (delay.start, delay.stop) == (5, 29)
    np.testing.assert_array_equal(out[:, :13], q[:, :13])
    np.testing.assert_array_equal(np.where(out[:, 13] != q[:, 13])[0], np.arange(5, 29))
    assert not q[5:, 13].any()
    row = {"branch": "delay", "delay": [5, 29]}
    recorded = {"requested": q, "q": q[::8], "dz": np.zeros((48, 2))}
    np.testing.assert_array_equal(check_intervention(row, out, recorded), q)
    with pytest.raises(ValueError, match="interval"):
        check_intervention(dict(row, delay=[5, 28]), out, recorded)
    out[8, 4] = 0
    with pytest.raises(ValueError, match="commands"):
        check_intervention(row, out, recorded)


def test_recovery_audit_distinguishes_retries_and_true_rescues():
    events = [
        {
            "latency_ms": 10,
            "retry": True,
            "buffer_reset": i == 0,
            "verified": i == 0,
            "forecast": 0.1,
            "gate": 0.1,
            "retry_p": 0.9,
            "recovery_block": i,
            "hand_back": i == 2,
        }
        for i in range(3)
    ]
    check_events({"events": events, "interventions": 3})
    with pytest.raises(ValueError, match="recovery"):
        check_events({"events": events[1:], "interventions": 2})
    rows = [
        {
            "task": "a",
            "start": i,
            "prefix_equal": True,
            "a": {"success": False, "fault": [17, 33]},
            "b": {
                "success": i < 2,
                "fault": [17, 33],
                "resets": [32, 96] if i == 2 else [40],
            },
        }
        for i in range(3)
    ]
    clean = [{"task": "a", "start": i, "a": {"success": i != 1}} for i in range(3)]
    assert disrupted(rows, clean) == {
        "normal_success": 2,
        "failed_with_fault": 2,
        "rescued": 1,
        "rescued_with_equal_prefix_reset": 1,
    }
    stat = intervention_summary(rows)
    assert stat["repeated"] == {"success": 0, "n": 1}
    assert stat["after_fault_stop"] == {"success": 2, "n": 2}


def test_only_verified_success_against_failed_continuation_teaches_motion():
    pair = {
        "teacher": True,
        "initial": "bytes",
        "success": True,
        "steps": 74,
        "peak": 0.02,
        "continuation": {"success": False, "steps": 55},
    }
    assert verified(pair)
    for k, v in [
        ("teacher", False),
        ("success", False),
        ("initial", ""),
        ("steps", 24),
        ("peak", 0.001),
        ("continuation", None),
        ("continuation", {"success": True, "steps": 55}),
    ]:
        assert not verified({**pair, k: v})
    scene = {
        "task": "task",
        "start": 1200000,
        "seed": 1200003,
        "rgb": "rgb",
        "plan": "plan",
        "expert_success": True,
        "transfer": False,
        "split": "train",
    }
    row = dict(scene, source="expert")
    validate(row, scene, scene)
    for k, v in [("transfer", True), ("split", "test"), ("rgb", "wrong"), ("seed", 3)]:
        with pytest.raises(ValueError):
            validate(row, scene, {**scene, k: v})
    with pytest.raises(ValueError):
        validate(row, scene, scene, source="release", plan="plan")


def test_tasks_and_seed_ranges_are_disjoint():
    cfg = json.loads(CONFIG.read_text())
    assert not set(cfg["recovery_tasks"]) & set(cfg["transfer_tasks"])
    assert len(cfg["recovery_tasks"]) == 10 and len(cfg["transfer_tasks"]) == 6
    seen = set()
    for key, spec in cfg["cohorts"].items():
        seeds = set(range(spec["first"], spec["first"] + 100 * spec["count"]))
        assert not seen & seeds
        seen |= seeds
        if key != "train":
            assert spec["language"] == "unseen"
    assert [i for i in range(32) if fold(1200000 + i * 100) == "val"] == [4, 12, 20, 28]
    wider = json.loads(CONFIG.with_name("generalization.json").read_text())
    assert len(set(wider["recovery_tasks"])) == 38
    assert len(set(wider["transfer_tasks"])) == 12
    assert not set(cfg["recovery_tasks"] + wider["recovery_tasks"]) & set(
        wider["transfer_tasks"]
    )
    assert set(cfg["transfer_tasks"]) <= set(wider["transfer_tasks"])
    for spec in wider["cohorts"].values():
        seeds = set(range(spec["first"], spec["first"] + 100 * spec["count"]))
        assert not seen & seeds
        seen |= seeds


@pytest.mark.parametrize("steps", [1, 2, 3])
def test_cold_then_recurrent_have_the_same_clock_as_training(steps):
    x = None
    for t in range(6):
        noise = torch.ones((2, 8 if t else 32, 14))
        x = stair.shift(x, noise)
        for i, j in stair.ticks(t == 0, steps):
            sig, mask = stair.clock(torch.tensor([i, i]), torch.tensor([j, j]), steps)
            torch.testing.assert_close(
                x, stair.expand(sig).expand_as(x), atol=3e-6, rtol=0
            )
            x = stair.advance(x, torch.ones_like(x), mask, steps)
        torch.testing.assert_close(
            x[:, :8], torch.zeros_like(x[:, :8]), atol=3e-6, rtol=0
        )
    assert len(list(stair.ticks(True, steps))) == steps * 4
    assert len(list(stair.ticks(False, steps))) == steps


def test_react_warmup_matches_training_for_all_positions_under_exact_velocity():
    rng = torch.Generator().manual_seed(23)
    pose = torch.randn(2, 14, generator=rng)
    eps = torch.randn(2, 56, 14, generator=rng)
    truth = torch.cat(
        (pose[:, None].expand(-1, 24, -1), torch.randn(2, 32, 14, generator=rng)), 1
    )
    tau = torch.tensor([0.25, 0.50, 0.75, 1.0]).repeat_interleave(8)[None, :, None]
    starts = []

    def exact_update(x):
        i = len(starts) * 8
        starts.append(i)
        u, e = truth[:, i : i + 32], eps[:, i : i + 32]
        torch.testing.assert_close(x, (1 - tau) * u + tau * e, atol=1e-6, rtol=0)
        return x - (e - u) / 4

    out = warm_start(pose, eps[:, 24:], eps[:, :24], exact_update)
    assert starts == [0, 8, 16, 24]
    torch.testing.assert_close(out[:, :8], truth[:, 24:32], atol=1e-6, rtol=0)
    torch.testing.assert_close(out, torch.lerp(truth[:, 24:], eps[:, 24:], tau - 0.25))


def test_react_discarded_prefix_does_not_change_future_source_noise():
    source = torch.randn(1, 32, 14)
    pose = torch.randn(1, 14)
    out = warm_start(pose, source, torch.randn(1, 24, 14), lambda x: x)
    assert torch.equal(out, source)
    with pytest.raises(ValueError):
        warm_start(pose, source, torch.randn(1, 8, 14), lambda x: x)


def test_absolute_windows_cover_every_action_and_never_take_the_next_episode():
    for frames in [1, 7, 8, 9, 24, 25, 32, 33, 65]:
        q = np.arange((frames + 1) * 14, dtype=np.float32).reshape(-1, 14)
        state, u, n, phase = windows(q[:-1], q[1:])
        data = np.column_stack([state, u.reshape(len(n), -1), n, phase])
        full, valid = commands(data, frames)
        for t, row in enumerate(full):
            assert valid[t] == min(32, frames - t * 8)
            np.testing.assert_array_equal(
                row, q[np.minimum(frames, 1 + t * 8 + np.arange(32))]
            )
        if frames > 8:
            data[1, 14] += 2
            with pytest.raises(ValueError):
                commands(data, frames)
    eps = [{"id": i, "n": i + 1} for i in range(28)]
    shards, sizes = partition(eps, 3)
    assert sorted(ep["id"] for s in shards for ep in s) == list(range(28))
    assert sum(sizes) == sum(range(1, 29))


def make_net(language=False):
    stats = {
        k: [v] * 14
        for k, v in {
            "q_mean": 0,
            "q_std": 1,
            "low": -3,
            "high": 3,
            "scale": 0.2,
        }.items()
    }
    return ContactWAM(stats, choices=True, language=language)


def test_natural_errors_rejoin_before_measuring_a_difference():
    path = np.repeat(np.linspace(0, 1, 90, dtype=np.float32)[:, None], 14, axis=1)
    path[:, 6::7] = 1
    path[42:, 6] = 0
    source = path.copy()
    for start, cmd, stop in (
        (*advance_grasp(path, 42, 42, 12), 42),
        (*offset_grasp(path, 42, 42, -0.075), 50),
        (*shallow_grasp(path, 42, 22), 58),
    ):
        np.testing.assert_array_equal(cmd[:start], source[:start])
        np.testing.assert_array_equal(cmd[stop:], source[stop:])
        np.testing.assert_array_equal(cmd[:, 7:], source[:, 7:])
        assert not np.array_equal(cmd[start:stop], source[start:stop])
    np.testing.assert_array_equal(path, source)
    both = path.copy()
    both[42:, 13] = 0
    _, cmd = advance_grasp(both, 42, 42, 12)
    assert np.all(cmd[30, 6::7] == 0)
    assert fold(1240200) == "train" and fold(1240300) == "val"


def test_crossed_action_targets_follow_measured_outcomes():
    ok = {"success": True, "steps": 40}
    fail = {"success": False, "steps": 41}
    row = dict(
        **ok,
        initial="miss",
        remaining=60,
        continuation=fail,
        intact={"initial": "held", "nominal": ok, "alternative": fail},
    )
    result = outcomes(row)
    np.testing.assert_array_equal(result, [[True, False], [False, True]])
    for change in [{"initial": "held"}, {"remaining": 39}, {"continuation": None}]:
        with pytest.raises(ValueError):
            outcomes(dict(row, **change))
    expected = torch.from_numpy(result)[None]
    risk = torch.zeros((1, 2, 2), requires_grad=True)
    outcome_loss(risk, expected).backward()
    assert torch.equal(risk.grad > 0, expected)
    tied = outcome_loss(risk, torch.ones_like(expected))
    torch.testing.assert_close(tied, torch.tensor(2.0).log())


def test_only_prior_proposals_and_recorded_history_determine_motion():
    q = np.ones(14, dtype=np.float32)
    chunks = np.tile(q, (32, 1))
    chunks[18:, 6] = 0
    assert commit_length(q, chunks, 24, False) == 24
    assert commit_length(q, chunks, 24, True) == 16
    assert commit_length(q, chunks[16:], 16, True) == 8
    motion = Progress(np.ones(14))
    for _ in range(8):
        assert motion.update(q, chunks[:8]) is None
    assert motion.update(q, chunks[:8]) == 0
    assert motion.update(q, chunks[-8:]) > 0
    assert motion.update(q, None) is None and motion.update(q, chunks[:8]) is None


def test_text_and_both_action_candidates_are_grounded_in_each_state():
    torch.manual_seed(401)
    net = make_net(language=True)
    z = torch.randn(4, 48, 24, 20, requires_grad=True)
    q = torch.zeros(2, 14)
    words = torch.randn(2, 5, 4096)
    text = pooled(words)
    torch.testing.assert_close(
        text, pooled(torch.nn.functional.pad(words, (0, 0, 0, 6)))
    )
    with pytest.raises(ValueError):
        net.evidence(z[:2], q)
    h = net.evidence(z[:1].expand(2, -1, -1, -1), q, text)
    assert not torch.allclose(h[0], h[1])
    u = torch.randn(2, 8, 14, requires_grad=True)
    alt = torch.randn_like(u, requires_grad=True)
    group = {
        "intact": torch.tensor([0, 2]),
        "z": torch.tensor([1, 3]),
        "nominal": u,
        "correction": alt,
        "q": q,
        "language": text,
    }
    pred = net.crossed_risks(z, group)
    for state in range(2):
        feat = net.evidence(z[state::2], q, text)
        for cmd, action in enumerate((u, alt)):
            torch.testing.assert_close(pred[:, state, cmd], net.risk(feat, q, action))
    pred.sum().backward()
    for tensor in (z, u, alt, net.evidence.instruction[0].weight):
        assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0


def test_gate_uses_visual_evidence_and_consequence_differentiates_actions():
    torch.manual_seed(123)
    net = make_net()
    q = torch.ones(2, 14)
    q[:, 6] = 0
    img = torch.randn(2, 48, 24, 20)
    img[1] = img[0]
    img[1, :, 16:, 10:] *= -1
    same = net.evidence(img, q)
    torch.testing.assert_close(same[0], same[1])
    q[:, 2] = 9
    torch.testing.assert_close(net.evidence(img, q), same)
    img[1, :, 16:, :10] *= -1
    h = net.evidence(img, q)
    assert not torch.allclose(h[0], h[1])
    a = torch.randn(2, 8, 14, requires_grad=True)
    future, current, forecast = net.outcome(h, q, a)
    logit = net.risk(h, q, a, future)
    for x in (forecast, logit):
        g = torch.autograd.grad(x.sum(), a, retain_graph=True)[0]
        assert torch.isfinite(g).all() and g.abs().sum() > 0
    assert torch.equal(decide(current, forecast, "current"), current)
    assert torch.equal(decide(current, forecast, "future"), forecast)
    torch.testing.assert_close(
        decide(current, forecast, "joint"), (current + forecast) * 0.5
    )
    with pytest.raises(ValueError):
        decide(current, forecast, "truth")


def test_goal_queries_use_language_and_do_not_receive_future_images_at_inference():
    torch.manual_seed(99)
    net = Goals().eval()
    words = torch.randn(2, 7, 4096)
    words[:, 4:] = 0
    language = net.instruction(words)
    z = torch.randn(1, 48, 24, 20).repeat(2, 1, 1, 1)
    h = torch.randn(1, 192).repeat(2, 1)
    inject, goals, desired = net(language, z, h, torch.ones(2, 14))
    assert inject.shape == (2, 32, 1024) and not inject.any()
    assert not torch.allclose(goals[0], goals[1])
    assert (
        torch.autograd.grad(desired.sum(), goals, allow_unused=True, retain_graph=True)[
            0
        ]
        is None
    )
    valid = torch.ones(2, 4, dtype=torch.bool)
    valid[:, 3] = False
    target = torch.randn_like(goals)
    actions = torch.randn(2, 32, 14)
    losses = net.loss(h, goals, desired, target, actions, valid)
    target[:, 3] += 100
    actions[:, 24:] += 100
    for before, after in zip(
        losses, net.loss(h, goals, desired, target, actions, valid), strict=True
    ):
        torch.testing.assert_close(before, after)


def test_paired_denominators_and_retention_take_precedence():
    def row(a, b, retry):
        return {
            "task": "a",
            "prefix_equal": True,
            "a": {"success": a},
            "b": {"success": b, "resets": [32] if retry else [], "fault": [0, 16]},
        }

    result = stats(
        [
            row(True, True, False),
            row(False, True, True),
            row(True, False, True),
            row(False, False, False),
        ]
    )
    assert [
        result[k] for k in ("wins", "losses", "both", "neither", "wins_with_reset")
    ] == [1] * 5
    assert result["n"] == 4 and result["gain"] == 0
    assert sign_test(13, 0) == pytest.approx(2 / 2**13)
    assert sign_test(0, 0) == 1
    assert grade({"dev-normal": {"all": result}}) == [1, 2, -1, -2]

    def case(gain, wins):
        return {
            "dev-normal": {"all": {"gain": gain, "b": 29 + gain, "resets": 1}},
            "dev-pulse": {"all": {"b": wins, "resets": 5}},
        }

    assert grade(case(0, 20)) > grade(case(-2, 28))


def test_manifest_includes_decision_settings_and_detects_tampering(tmp_path):
    folder = tmp_path / "full/epoch-03"
    folder.mkdir(parents=True)
    weight = folder / "policy.safetensors"
    weight.write_bytes(b"demo")
    sha = hashlib.sha256(weight.read_bytes()).hexdigest()
    meta = {
        "format": "sgr-feedback-v3",
        "release": RELEASE,
        "threshold_age": 8,
        "weights_sha256": sha,
    }
    (folder / "policy.json").write_text(json.dumps(meta))
    p = register(tmp_path, "full", "full/epoch-03")
    assert registered(tmp_path)["full"] == p
    sig = variant(folder, tmp_path / "variants/later", threshold_age=16)
    assert sig != p["signature"]
    stem = tmp_path / "run"
    row = {
        "seed": 1,
        "task": "t",
        "instruction": "i",
        "rgb": "r",
        "initial": {},
        "weights": sha,
        "branch": "pulse",
        "signature": manifest_hash(meta),
        "tag": "full",
    }
    stem.with_suffix(".json").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="configuration"):
        complete(stem, row, "full", sha, "pulse", sig)
    weight.write_bytes(b"bad")
    with pytest.raises(ValueError):
        registered(tmp_path)
