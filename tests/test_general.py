"""CPU contract tests. No optimizer or trained policy required."""

from argparse import Namespace
from dataclasses import replace
import json
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from XPolicyLab.policy.SGR_WAM.model import Model
from XPolicyLab.utils.process_data import encode_image_bit, pack_robot_state
from sgr.general import prepare
from sgr.general.data import Windows, index, records, split_for, validate
from sgr.general.evaluate import evaluate, scores
from sgr.general.model import Config, WAM
from sgr.general.observations import ACTION_DIM, CAMERAS, joint_action, robot
from sgr.general.policy import Bundle, Policy, digest, export
from sgr.general.rollout import delayed, episodes, outcome
from sgr.general.sim import jobs_for
from sgr.general.train import loss
from web.policy import model_config

H = 4


def obs(i=0):
    return dict(
        env_idx=i,
        state=joint_action(np.zeros(ACTION_DIM)),
        instruction="Push away.",
        vision={
            cam: {"color": np.full((32, 48, 3), 30 + i, dtype=np.uint8)}
            for cam in CAMERAS
        },
    )


def make_demo(root, task, number, offset=0):
    path = root / task / "arx_x5/data" / f"episode_{number:07}.hdf5"
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 9
    with h5py.File(path, "w") as f:
        f["instruction"] = "Push away."
        f["additional_info/frequency"] = 25
        for group in ("action", "state"):
            a = (np.arange(n) + offset + (group == "action")) / 10.0
            for name, part in joint_action(np.zeros(ACTION_DIM)).items():
                f[f"{group}/{name}s"] = np.repeat(a[:, None], len(part), axis=1)
        for cam in CAMERAS:
            frames = np.zeros((n, 32, 48, 3), dtype=np.uint8)
            frames[..., 0] = np.arange(n)[:, None, None] * 26
            f[f"vision/{cam}/colors"] = np.asarray(encode_image_bit(frames))
    return path


def options(root, out, **kwargs):
    return Namespace(
        **(
            dict(
                root=root,
                out=out,
                base=None,
                tasks=["stack_blocks", "push_T"],
                holdout=["stack_blocks"],
                limit=None,
                horizon=H,
                stride=2,
                workers=1,
                labels=[],
                rollouts=[],
                objective="native",
                encoder=None,
                device="cpu",
            )
            | kwargs
        )
    )


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    for idx in (0, 8, 9):
        make_demo(tmp_path, "push_T", idx, 0 if idx == 0 else 400)
    make_demo(tmp_path, "stack_blocks", 0, 800)
    monkeypatch.setattr(
        prepare, "embed", lambda sentences, *_: torch.ones(len(sentences), 16)
    )
    root = tmp_path / "base"
    prepare.build(options(tmp_path, root))
    return root


def mock_checkpoint(tmp_path, prepared, mode):
    data = Windows(prepared, "train", "taught")
    net = WAM(Config(16, H, width=32), data.meta["stats"])
    root = tmp_path / mode
    # Temporary random tensors test the file protocol, never shipped as trained weights.
    export(
        root,
        net,
        data.meta,
        data.vectors,
        mode=mode,
        step=1,
        data_hash=digest(prepared / "index.json"),
    )
    return root


def test_split_and_alignment(prepared):
    table = index(prepared)
    assert (
        table["stats"]["high"][0] < 1
    )  # val, test and held-out tasks have huge target offsets
    for split in ("train", "val", "test", "transfer"):
        assert len(Windows(prepared, split, "taught")) == 3
        assert not len(Windows(prepared, split, "observed"))
    x = Windows(prepared, "train", "taught")[1]
    assert x["y"] == -1 and x["start"] == 2
    assert x["action"][:, 0].tolist() == pytest.approx([0.3, 0.4, 0.5, 0.6])
    assert x["q"][0] == pytest.approx(0.2)
    assert x["rgb"][0, 0, 0, 0] > 40 and x["rgb"][0, 0, 0, 2] < 5
    assert [split_for("t", seed=i) for i in (0, 1, 2)] == ["train", "val", "test"]
    assert split_for("t", seed=0, heldout=["t"]) == "transfer"


def test_external_labels_and_bce(prepared, tmp_path):
    labels = tmp_path / "labels.jsonl"
    annotation = dict(task="push_T", episode="episode_0000000", horizon=H)
    labels.write_text(
        "".join(
            json.dumps(dict(annotation, start=t, y=y)) + "\n"
            for t, y in ((1, 0), (4, 1))
        )
    )
    dest = tmp_path / "jointdata"
    prepare.build(
        options(tmp_path, dest, tasks=None, holdout=[], base=prepared, labels=[labels])
    )
    y = Windows(dest, "train", "observed")
    x = Windows(dest, "train", "taught")
    assert [x[i]["start"] for i in range(len(x))] == [0, 2, 4]
    assert [y[i]["start"] for i in range(len(y))] == [1, 4]
    assert [y[i]["y"] for i in range(len(y))] == [0.0, 1.0]
    with torch.inference_mode():
        net = WAM(Config(16, H, width=32), x.meta["stats"])
        bx = next(iter(DataLoader(x, 2)))
        by = next(iter(DataLoader(y, 2)))
        total, parts = loss(net, bx, by)
        assert total.item() == pytest.approx(parts.sum().item()) and 0 < parts[1]
        with pytest.raises(ValueError, match="masked"):
            loss(net, bx, bx)
        assert evaluate(net, dest, "train")["push_T"]["progress"]["n"] == 2
    labels.write_text(json.dumps(dict(annotation, start=0, y=0, imitate=True)))
    with pytest.raises(ValueError):
        prepare.annotations([labels], H)


def test_forward_only_does_not_build_optimizer(prepared, monkeypatch):
    from sgr.general import train

    monkeypatch.setattr(
        torch.optim, "AdamW", lambda *a, **k: pytest.fail("no optimizer in --check")
    )
    args = Namespace(
        data=prepared,
        device="cpu",
        batch=2,
        seed=4,
        workers=0,
        critic="full",
        mode="bc",
        check=True,
        init=None,
        width=32,
        weight=1,
        backbone=None,
    )
    train.run(args)
    with pytest.raises(ValueError, match="both observed"):
        train.run(Namespace(**(vars(args) | {"mode": "joint"})))


def test_logits_depend_on_action_and_reorder(prepared):
    net = WAM(Config(16, H, width=32), index(prepared)["stats"])
    b = next(iter(DataLoader(Windows(prepared, "train", "taught"), batch_size=1)))
    a = torch.stack([b["action"], b["action"] + 0.6], 1)
    with torch.inference_mode():
        c = net.encode(b["rgb"], b["q"], b["text"])
        p = net.logits(c, b["q"], a)
        assert p.shape == (1, 2) and not torch.allclose(p[:, 0], p[:, 1])
        torch.testing.assert_close(net.logits(c, b["q"], a.flip(1)), p.flip(1))
        net.cfg = replace(net.cfg, critic="no_action")
        p = net.logits(c, b["q"], a)
        torch.testing.assert_close(p[:, 0], p[:, 1])
        net.cfg = replace(net.cfg, critic="no_image")
        c2 = net.encode(255 - b["rgb"], b["q"], b["text"])
        torch.testing.assert_close(net.logits(c, b["q"], a), net.logits(c2, b["q"], a))


def test_observed_outcome_and_controls():
    assert outcome(np.array([1]), np.array([1]), "native", complete=False) == -1
    assert outcome(np.array([1]), np.array([2]), "native", complete=False) == 1
    assert (
        outcome(
            np.zeros((2, 3)), np.array([[0, 0, 0], [0.05, 0, 0]]), "move", complete=True
        )
        == 1
    )
    assert (
        outcome(
            np.zeros((2, 3)), np.array([[0, 0, 0], [0.05, 0, 0]]), "lift", complete=True
        )
        == 0
    )
    assert scores([1, 1, 0, 0], [0.8, 0.8, 0.4, 0.4])["auc"] == 1
    assert scores([1, 0], [0.5, 0.5])["auc"] == 0.5
    assert scores([1], [0.5])["auc"] is None
    action = np.arange(10).reshape(5, 2)
    assert delayed(action, np.array([-1, -1]), 2).tolist() == [
        [-1, -1],
        [-1, -1],
        [0, 1],
        [2, 3],
        [4, 5],
    ]
    r = records(1, H)
    r["q"], r["action"], r["teach"], r["y"], r["start"] = 0, 0, True, 0, 0
    with pytest.raises(ValueError, match="failed outcome"):
        validate(r)


def test_bundle_and_replanning(prepared, tmp_path, monkeypatch):
    root = mock_checkpoint(tmp_path, prepared, "joint")
    bundle = Bundle(root, "cpu")

    def rank_last(context, state, actions):
        return torch.arange(actions.shape[1])[None].float()

    monkeypatch.setattr(bundle.net, "logits", rank_last)
    agent = Policy(bundle, replan=2)
    first = Policy(bundle, mode="first", replan=2)
    for i in range(5):
        _, x = agent.act(obs())
        _, baseline = first.act(obs())
        if i % 2:
            assert x is baseline is None
        else:
            assert x["step"] == i and x["selected"] == 3 and baseline["selected"] == 0
            assert x["scores"] == baseline["scores"]
    bc = Bundle(mock_checkpoint(tmp_path, prepared, "bc"), "cpu")
    with pytest.raises(ValueError, match="Ranking"):
        Policy(bc, replan=2)
    assert not Policy(bc, "first", replan=2).act(obs())[1]["scores"]
    with (root / "policy.safetensors").open("ab") as f:
        f.write(b"torn write")
    with pytest.raises(ValueError):
        Bundle(root)


def test_xpolicy_and_web_local_weights(prepared, tmp_path, monkeypatch):
    folder = mock_checkpoint(tmp_path, prepared, "joint")
    monkeypatch.setenv("SGR_WAM_CHECKPOINT", str(folder))
    monkeypatch.setenv("EVAL_WEB_DIR", str(tmp_path))
    cfg = dict(task="stack_blocks", seed=1, policy="sgr_general")
    settings = model_config(tmp_path, cfg, 0)
    assert settings["decision"] == "rank" and settings["checkpoint_path"] == str(folder)
    assert (
        json.loads((tmp_path / "weights.json").read_text())["taskSplit"] == "held_out"
    )
    adapter = Model(settings | {"device": "cpu", "replan": 2})
    adapter.update_obs_batch([obs(8), obs(3)])
    rows = adapter.get_action_batch([3, 8])
    assert all(len(x) == 1 for x in rows)
    assert pack_robot_state({"state": rows[0][0]}, "joint", robot()).shape == (
        ACTION_DIM,
    )
    adapter.update_obs_batch([obs(8)])
    adapter.get_action_batch()
    assert adapter.agents[8].tick == 2 and adapter.agents[3].tick == 1
    assert [
        d["env"] for d in json.loads((tmp_path / "decisions.json").read_text())
    ] == [3, 8]
    adapter.reset()
    with pytest.raises(RuntimeError):
        adapter.get_action()
    adapter.update_obs(obs(3))
    assert len(adapter.get_action()) == 1
    assert json.loads((tmp_path / "decisions.json").read_text())[-1]["episode"] == 2


class StubEnv:
    """Two slots, one successful early termination and one no-progress timeout."""

    def __init__(self):
        self.num_envs = 2
        self.end_flag = [False, False]
        self.unstable_envs = set()
        self.success = [True, True]
        self.take_action_cnt = [0, 0]
        self.reward_manager = SimpleNamespace(
            check_list=[[1], [1]],
            score_completed_count=[0, 0],
            score_achieved=[[], []],
            get_score=lambda reward_lst: [100 * int(v) for v in reward_lst],
        )
        self.obs_manager = SimpleNamespace(
            render_for_capture=lambda: None,
            get_obs=lambda env_idx_list: {i: obs(i) for i in env_idx_list},
        )

    def is_episode_end(self):
        return all(self.end_flag)

    def get_running_env_idx_list(self):
        return [i for i, f in enumerate(self.end_flag) if not f]

    def take_action_batch(self, actions, active):
        assert len(actions) == len(active)
        for i in active:
            self.take_action_cnt[i] += 1
            if self.take_action_cnt[i] == [3, 6][i]:
                self.end_flag[i] = True
                self.success[i] = i == 0


def test_rollout_repack_and_transfer(prepared, tmp_path):
    args = Namespace(
        task="push_T",
        mode="collect",
        seed=0,
        noise=1,
        at=0,
        lag=1,
        policy="first",
        start=0,
        count=1,
        candidates=2,
        steps=2,
        out=tmp_path / "trials",
        objective="native",
    )
    jobs = jobs_for(args)
    root = mock_checkpoint(tmp_path, prepared, "bc")
    episodes(StubEnv(), args, Bundle(root, "cpu"), jobs)
    target = tmp_path / "augmented"
    prepare.build(
        options(
            tmp_path, target, base=prepared, tasks=None, holdout=[], rollouts=[args.out]
        )
    )
    obsdata = Windows(target, "train", "observed")
    assert len(obsdata) == 2 and obsdata.positives == 1
    assert len(Windows(target, "train", "taught")) == 3
    assert not Windows(target, "transfer", "observed")
    assert index(target)["summary"]["train"]["windows"] == 6
    with pytest.raises(FileExistsError):
        episodes(StubEnv(), args, Bundle(root, "cpu"), jobs)


def test_paired_rollout_report(prepared, tmp_path):
    from sgr.general.report import summarize

    args = Namespace(
        task="push_T",
        mode="evaluate",
        seed=2,
        noise=1,
        at=0,
        lag=0,
        policy="paired",
        start=1,
        count=1,
        candidates=2,
        steps=2,
        replan=2,
        out=tmp_path / "paired",
        objective="native",
    )
    bundle = Bundle(mock_checkpoint(tmp_path, prepared, "joint"), "cpu")
    episodes(StubEnv(), args, bundle, jobs_for(args))
    files = list(args.out.rglob("*.json"))
    report = summarize(files)
    assert report[0]["paired"]["n"] == 1
    assert abs(report[0]["paired"]["success_change_pp"]) == 100
    assert not list(args.out.rglob("*.npz"))
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(files + files)


def test_both_gradients_reach_shared_memory_without_an_update(prepared):
    data = Windows(prepared, "train", "taught")
    batch = next(iter(DataLoader(data, batch_size=2)))
    net = WAM(Config(16, H, width=32), data.meta["stats"])
    before = {k: v.clone() for k, v in net.state_dict().items()}
    semantic = dict(batch, y=torch.tensor([1.0, 0.0]))
    value, _ = loss(net, batch, semantic)
    gradients = torch.autograd.grad(
        value, [net.flow[-1].weight, net.effect[-1].weight, net.patch[1].weight]
    )
    assert all(g.isfinite().all() and g.abs().sum() > 0 for g in gradients)
    assert all(torch.equal(before[k], v) for k, v in net.state_dict().items())


def test_joint_warm_start_is_forward_only(prepared, tmp_path, monkeypatch):
    from sgr.general import train

    bc = mock_checkpoint(tmp_path, prepared, "bc")
    monkeypatch.setattr(
        torch.optim, "AdamW", lambda *a, **k: pytest.fail("no optimizer in --check")
    )
    labels = tmp_path / "events.jsonl"
    labels.write_text(
        "".join(
            json.dumps(
                dict(task="push_T", episode="episode_0000000", start=t, horizon=H, y=y)
            )
            + "\n"
            for t, y in [(0, 1), (2, 0)]
        )
    )
    dest = tmp_path / "with-labels"
    prepare.build(
        options(tmp_path, dest, base=prepared, tasks=None, holdout=[], labels=[labels])
    )
    args = Namespace(
        data=dest,
        device="cpu",
        batch=2,
        seed=6,
        workers=0,
        critic="full",
        mode="joint",
        check=True,
        init=bc,
        width=32,
        weight=1.0,
        backbone=None,
    )
    train.run(args)


def test_validation_cache_uses_only_frozen_features(prepared, monkeypatch):
    data = Windows(prepared, "val", "taught")
    net = WAM(Config(16, H, width=32), data.meta["stats"])
    batches = []
    expected = evaluate(net, prepared, "val", batch_size=2)
    first = evaluate(net, prepared, "val", batch_size=2, frozen_batches=batches)
    assert expected == first
    assert len(batches) == 2 and all("rgb" not in x for _, _, x in batches)
    monkeypatch.setattr(
        net, "visual_tokens", lambda *a: pytest.fail("vision called twice")
    )
    assert (
        evaluate(net, prepared, "val", batch_size=2, frozen_batches=batches) == expected
    )


def test_async_checkpoint_is_independent_and_resumable(prepared, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from sgr.general.train import checkpoint, resume

    demo = Windows(prepared, "train", "taught")
    cfg = Config(16, H, width=32)
    net = WAM(cfg, demo.meta["stats"])
    args = Namespace(mode="bc", out=tmp_path / "save", steps=3, resume=True)
    optim = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad])
    # Simulate existing optimizer moments without performing a WAM update.
    param = net.position
    expected = param.detach().clone()
    optim.state[param] = dict(
        step=torch.tensor(1.0),
        exp_avg=torch.ones_like(param),
        exp_avg_sq=torch.ones_like(param),
    )
    with ThreadPoolExecutor(1) as pool:
        job = checkpoint(
            args, net, optim, demo.meta, demo.vectors, 1, "data-test", pool=pool
        )
        with torch.no_grad():
            param.zero_()
            optim.state[param]["exp_avg"].zero_()
        job.result()
    step, _ = resume(args, net, optim, "data-test", demo.meta)
    assert step == 1 and torch.equal(param, expected)
    assert optim.state[param]["exp_avg"].min() == 1
    with pytest.raises(ValueError, match="Resume"):
        resume(args, net, optim, "other-data", demo.meta)
