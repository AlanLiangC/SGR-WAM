"""Exercise interruption, selection and independent test order using tiny CPU tensors."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sgr.e2e import checkpoint as ck
from sgr.e2e import read, status, write
from sgr.e2e.optim import ShardedAdam
from sgr.streams import config


class Toy(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.semantic = nn.Linear(2, 2)
        self.phase = "warm"

    def parts(self):
        return {"semantic": self.semantic}

    def configure(self, phase):
        self.phase = phase


@unittest.skipUnless(
    importlib.util.find_spec("nomoswam"), "uses the FastWAM environment"
)
class JobTests(unittest.TestCase):
    def test_fork_prefix_stops_before_labels_and_shorter_sequences_freeze(self):
        from sgr.streams import policy

        # Segment A has three ticks, segment B has five. At A's fourth
        # observation joint value 4 must never be read during pre-roll.
        q = torch.arange(1, 11).float()
        tracks = {
            "q": q[:, None],
            "u": q[:, None, None].expand(-1, 8, 1),
            "z": q[:, None],
        }
        pair = {
            "first": torch.tensor([0, 4]),
            "ticks": torch.tensor([3, 5]),
            "text": q[:2, None],
            "language": q[:2, None],
            "q": q[[3, 9], None],
            "intact": torch.tensor([[2.0], [6.0]]),
            "z": torch.tensor([[3.0], [7.0]]),
            "outcomes": torch.full((2, 2, 2), float("nan")),
        }
        model = Toy(config("oneflow"))
        model.solver = SimpleNamespace(endpoint=lambda x: x)
        model.train()
        model.semantic.eval()
        strength = torch.tensor(1.0, requires_grad=True)
        seen = []

        def step(model, b, previous, noise):
            self.assertFalse(model.training)
            self.assertNotIn("outcomes", b)
            if not torch.is_grad_enabled():
                self.assertFalse(b["q"].eq(4).any() or b["q"].eq(10).any())
                return b["q"] if previous is None else previous + b["q"]
            self.assertTrue(torch.equal(noise[0], noise[1]))
            self.assertTrue(torch.equal(previous[0], previous[1]))
            self.assertTrue(torch.equal(b["past_u"][0], b["past_u"][1]))
            seen.append(len(noise))
            return previous + b["video"].squeeze(-1) * strength

        with patch.object(policy, "predict", step):
            pred = policy.decide(model, pair, tracks)
        self.assertEqual(seen, [2, 2])
        self.assertTrue(model.training)
        self.assertFalse(model.semantic.training)
        self.assertEqual(pred.flatten().tolist(), [8.0, 9.0, 41.0, 42.0])
        pred.sum().backward()
        self.assertEqual(strength.grad.item(), 18.0)

    def test_reverification_preserves_evidence_and_never_moves_training(self):
        from sgr.streams import train

        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        root, shared = tmp / "job", tmp / "cache"
        proof = root / "checks/accepted.json"
        for key, value in (
            ("PROOF", proof),
            ("SHARED", shared),
            ("RUN", root),
            ("STATES", root / "checkpoints"),
        ):
            self.enterContext(patch.object(train, key, value))
        write(proof, {"key": "old"})
        write(root / "eval/initial/demo.json", {"x": 1})
        write(root / "reports/initial.json", {"x": 2})
        train.retire_probe("old")
        self.assertTrue(proof.exists())
        train.retire_probe("new")
        self.assertFalse(proof.exists())
        self.assertEqual(read(next(shared.rglob("demo.json"))), {"x": 1})
        write(root / "run.json", {"key": "training"})
        write(proof, {"key": "new"})
        with self.assertRaises(FileExistsError):
            train.retire_probe("next")
        self.assertTrue(proof.exists())

    def test_interrupt_between_save_and_monitor(self):
        for name in ("oneflow",):
            self.interrupted_run(name)

    def interrupted_run(self, name):
        from sgr.e2e import train as base
        from sgr.streams import train

        with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for module, key, value in (
                (train, "RUN", root),
                (ck, "RUN", root),
                (status, "RUN", root),
                (train, "PROOF", root / "proof.json"),
                (base, "STATES", root / "checkpoints"),
                (train, "STATES", root / "checkpoints"),
            ):
                self.enterContext(patch.object(module, key, value))
            cfg = dict(
                config(name),
                world=1,
                evaluations_per_pass=1,
                checkpoints_per_pass=1,
                joint_passes=2,
            )
            calls = []
            plan = train.Plan(cfg, [1])
            self.assertEqual(plan.total, 4)

            class Local(train.Job):
                def __init__(self):
                    self.name, self.key = name, name
                    self.config, self.details = cfg, {}
                    self.data = SimpleNamespace(sizes=[1])
                    self.plan = plan
                    self.world, self.rank, self.step, self.device = (
                        1,
                        0,
                        0,
                        torch.device("cpu"),
                    )
                    torch.manual_seed(72)
                    self.model = Toy(cfg)
                    self.initial = ck.replica(self.model, 1)
                    self.opt = ShardedAdam(self.model.parts(), cfg, 0, 1)
                    self.memory = SimpleNamespace(report=lambda _: [{"used_pct": 75}])
                    self.status = status.Status(0)
                    self.status.start(plan)

                def phase(self, label):
                    self.model.configure(label)
                    self.opt.activate()
                    self.opt.zero()

                def say(self, *args):
                    pass

                def validate(self):
                    return {"step": self.step, "action": 0.01}

                def evaluate(self, tag, mode, panel="monitor", step=None):
                    step = self.step if step is None else step
                    calls.append((panel, tag, mode, step))
                    if panel == "monitor" and step == 3 and len(calls) == 3:
                        raise InterruptedError
                    # The best joint checkpoint must survive a lower final score.
                    return {
                        "success": int(step == 3),
                        "losses": 0,
                        "weights": ck.sample_signature(self.model),
                    }

            def toy_step(model, opt, data, plan, step, inspect):
                opt.zero()
                score = model.semantic(torch.ones(2)).square().sum()
                score.backward()
                norm = opt.step({"extra": 0.02})
                return {
                    "loss": float(score.detach()),
                    "grad": float(norm),
                    "choice_loss": None,
                    "action": 0.01,
                    "video": 0.03,
                    "retry": 0.5,
                }

            import time

            with (
                patch.object(train, "timing", lambda _: time.monotonic()),
                patch.object(train, "update", toy_step),
                patch.object(
                    train.dist, "broadcast_object_list", lambda *a, **kw: None
                ),
                patch.object(train, "results", lambda scores: scores),
            ):
                start = Local()
                write(
                    root / "proof.json",
                    {
                        "initialized": start.initial,
                        "plan": plan.description(),
                        "validation": {},
                    },
                )
                with self.assertRaises(InterruptedError):
                    start.train(resume=False)
                self.assertEqual(ck.latest(root / "checkpoints").name, "step-0000003")
                Local().train(resume=True)
                self.assertEqual([t[3] for t in calls], [1, 2, 3, 3, 4])
                self.assertEqual(read(root / "trained.json")["selected"], 3)
                self.assertEqual(read(root / "models/final/model.json")["step"], 4)
                Local().test()
                self.assertEqual(
                    [(mode, step) for _, _, mode, step in calls[-4:]],
                    [("release", 0), (name, 0), ("no_semantic", 3), (name, 3)],
                )
                scores = read(root / "done.json")["scores"]
                self.assertEqual(
                    scores["no_semantic"]["weights"], scores["trained"]["weights"]
                )
                self.assertEqual(
                    scores["trained"]["weights"],
                    read(root / "models/best/model.json")["replica"],
                )
                self.assertNotEqual(
                    scores["trained"]["weights"], scores["initialized"]["weights"]
                )
                self.assertEqual(read(root / "live.json")["state"], "done")
