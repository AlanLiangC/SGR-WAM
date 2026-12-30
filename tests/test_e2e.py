"""Finite, CPU-only regression tests for training, resumption and episode boundaries."""

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.multiprocessing import spawn

from sgr.e2e import checkpoint
from sgr.e2e.data import Data, order, reset_batch, windows
from sgr.e2e.decision import (
    command_loss,
    diagnostics,
    preference,
    preference_loss,
    summary,
)
from sgr.e2e.optim import ShardedAdam
from sgr.e2e.report import compare, gate_statistics, unique_first_frames
from sgr.e2e.video import times


class Tiny(nn.ModuleDict):
    phase = "joint"

    def parts(self):
        return self

    def configure(self, phase):
        if phase != self.phase:
            raise ValueError("Did not restore the training phase")
        return self


def train_tiny(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method="file://" + path, world_size=2, rank=rank
    )
    try:
        torch.manual_seed(20)
        # Rank zero has fewer resolved labels. The result after gradient
        # averaging should equal a single batch with every resolved label.
        for cold in (0, 1):
            count = 4 if rank else cold
            weight = torch.tensor(0.25, requires_grad=True)
            sign = (torch.arange(4) < count).float()
            error = (weight if rank else weight + 0.5).expand(4)
            loss = preference_loss(error, sign, 2)
            loss.backward()
            dist.all_reduce(weight.grad)
            expected = (4 * 0.25 + cold * 0.75) / (4 + cold)
            torch.testing.assert_close(weight.grad / 2, torch.tensor(expected))
        model = Tiny(
            {
                "video": nn.Linear(7, 5),
                "action": nn.Linear(7, 5),
                "semantic": nn.Linear(7, 5),
            }
        )
        baseline = copy.deepcopy(model)
        params = {
            "lr": {"video": 0.002, "action": 0.003, "extra": 0.004},
            "clip": 0.2,
            "decay": 0.01,
            "betas": [0.9, 0.98],
        }
        opt = ShardedAdam(model, params, rank, 2, cap=25)
        standard = torch.optim.AdamW(
            [
                {
                    "params": m.parameters(),
                    "lr": params["lr"]["extra" if key == "semantic" else key],
                }
                for key, m in baseline.items()
            ],
            weight_decay=0.01,
            betas=(0.9, 0.98),
        )

        def f(net, x):
            return sum(y(x) for y in net.values()).square().mean()

        for step in range(6):
            for net in (baseline, model):
                net["video"].requires_grad_(step >= 2)
                net["action"].requires_grad_(step >= 1)
            opt.activate()
            if step == 3:
                root = Path(path).parent / "checkpoints"
                checkpoint.save(root, model, opt, "tiny", {"step": step})
                original_state = checkpoint.optimizer_digests(opt)
                model = copy.deepcopy(model)
                for p in model.parameters():
                    p.data.zero_()
                opt = ShardedAdam(model, params, rank, 2, cap=25)
                resumed = checkpoint.restore(
                    checkpoint.latest(root), model, opt, "tiny"
                )
                assert resumed["step"] == step
                assert checkpoint.optimizer_digests(opt) == original_state
            opt.zero()
            standard.zero_grad()
            x = torch.randn(12, 7)
            for row in x.chunk(2)[rank].chunk(2):
                (f(model, row) / 2).backward()
            f(baseline, x).backward()
            actual = opt.step(params["lr"])
            expected = nn.utils.clip_grad_norm_(baseline.parameters(), 0.2)
            standard.step()
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
            for p, q in zip(model.parameters(), baseline.parameters(), strict=True):
                torch.testing.assert_close(p, q, rtol=1e-5, atol=2e-7)
        opt.release()
        assert all(p.grad is None for p in model.parameters())
    finally:
        dist.destroy_process_group()


class E2ETests(unittest.TestCase):
    def test_balanced_native_limits(self):
        from sgr.e2e.sim import distribute

        limits = [400, 400, 400, 800, 400, 600, 900, 400] * 3
        refs = {f"case-{i}": {"limit": n} for i, n in enumerate(limits)}
        rows = distribute(refs, 8)
        self.assertEqual(rows, distribute(dict(reversed(list(refs.items()))), 8))
        self.assertEqual(sorted(k for row in rows for k in row), sorted(refs))
        self.assertTrue(all(len(row) == 3 for row in rows))
        self.assertLessEqual(
            max(sum(refs[k]["limit"] for k in row) for row in rows), 1700
        )

    def test_preference_uses_only_resolved_outcomes(self):
        class Normalized:
            def norm(self, value, key):
                return value

        left, right = torch.zeros(2, 8, 14), torch.ones(2, 8, 14)
        b = {
            "nominal": left,
            "correction": right,
            "outcomes": torch.tensor(
                [[[1, 0], [0, 1]], [[0, 0], [1, 1]]], dtype=torch.bool
            ),
        }
        x = torch.stack([left, right], dim=1).flatten(0, 1)
        s, y = preference(Normalized(), b, x)
        torch.testing.assert_close(s, torch.tensor([[-1.0, 1.0], [-1.0, 1.0]]))
        torch.testing.assert_close(y, torch.tensor([[-1.0, 1.0], [0.0, 0.0]]))
        self.assertEqual(float(preference_loss(s - y, y)), 0.0)
        self.assertEqual(float(command_loss(Normalized(), b, x)), 0.0)
        x[:, 0, 0] += 0.5
        x[:, 0, 1] -= 0.5
        torch.testing.assert_close(preference(Normalized(), b, x)[0], s)
        x.requires_grad_()
        full = command_loss(Normalized(), b, x)
        self.assertGreater(float(full.detach()), 0.0)
        full.backward()
        self.assertFalse(x.grad[2:].count_nonzero())
        self.assertGreater(float(x.grad[0, 0, 0]), 0)
        self.assertLess(float(x.grad[0, 0, 1]), 0)
        row = summary(diagnostics(s, y))
        self.assertEqual((row["choice_hits"], row["choice_n"]), (2, 2))
        self.assertEqual((row["opposite_hits"], row["opposite_n"]), (1, 1))
        wrong = (-s).requires_grad_()
        preference_loss(wrong - y, y).backward()
        self.assertLess(float(wrong.grad[0, 1]), 0.0)
        self.assertGreater(float(wrong.grad[0, 0]), 0.0)
        self.assertFalse(wrong.grad[1].count_nonzero())
        self.assertEqual(float(preference_loss(s, torch.zeros_like(y))), 0.0)

    def test_unique_first_frame_keeps_first_task_before_scoring(self):
        first = {"task": "a", "rgb": "same", "success": False}
        second = {"task": "b", "rgb": "same", "success": True}
        other = {"task": "a", "rgb": "another", "success": True}
        self.assertEqual(unique_first_frames([first, second, other]), [first, other])

    def test_contact_signal_separates_exposure_from_success(self):
        data = [
            {"x": True, "x_peak_risk": 0.8, "x_mean_risk": 0.2},
            {"x": False, "x_peak_risk": 0.5, "x_mean_risk": 0.3},
            {"x": False, "x_peak_risk": 0.0, "x_mean_risk": 0.0},
        ]
        result = gate_statistics(data, "x", 0.1)
        self.assertEqual(result["risk_ge_half"], 2)
        self.assertEqual(result["risk_ge_half_and_failure"], 1)
        self.assertEqual(result["risk_ge_half_and_success"], 1)
        self.assertAlmostEqual(result["mean_episode_gate"], 0.25)

    def test_tied_success_count(self):
        rows = [
            {"base": True, "model": False},
            {"base": False, "model": True},
            {"base": False, "model": False},
            {"base": True, "model": True},
        ]
        comparison = compare(rows, "base", "model")
        self.assertEqual(comparison["gains"], 1)
        self.assertEqual(comparison["losses"], 1)
        self.assertEqual(comparison["delta_pp"], 0.0)
        self.assertEqual(comparison["sign_p"], 1.0)

    def test_task_grouping_preserves_shared_starts(self):
        rows = [
            {"task": task, "rgb": rgb, "base": False, "new": True}
            for task, rgb in (("A", "a"), ("B", "b"), ("A", "b"), ("C", "c"))
        ]
        result = compare(rows, "base", "new")
        self.assertEqual((result["clusters"], result["unique_starts"]), (2, 3))
        self.assertEqual(result["cluster_interval_pp"], [100.0, 100.0])
        self.assertEqual(result["cluster_sign_p"], 0.5)
        self.assertEqual(result["sign_p"], 0.125)

    def test_shard_optimizer(self):
        with tempfile.TemporaryDirectory() as folder:
            spawn(train_tiny, args=(str(Path(folder, "init")),), nprocs=2)

    def test_window_boundaries(self):
        eps = [
            {"id": 1, "n": 6, "start": 0, "frames": 41, "text": [0, 1]},
            {"id": 19, "n": 2, "start": 6, "frames": 10, "text": [2, 3]},
        ]
        q = np.zeros((8, 352), dtype=np.float32)
        for e in eps:
            for t in range(e["n"]):
                i = e["start"] + t
                q[i, :14] = i * 8
                q[i, 14:350] = np.repeat((i * 8 + np.arange(1, 25)), 14)
                q[i, 350] = min(24, e["frames"] - 8 * t)
        w = windows(q, np.zeros((8, 2, 2)), eps)
        self.assertEqual(w["before"].tolist(), [0, 0, 1, 2, 3, 4, 6, 6])
        self.assertEqual(w["future"][4].tolist(), [5, 5, 5, 5])
        self.assertEqual(
            w["has_past"].tolist(), [False, True, True, True, True, True, False, True]
        )
        self.assertEqual(w["length"].tolist(), [32, 32, 25, 17, 9, 1, 10, 2])
        self.assertEqual(w["train"].sum(), 6)
        self.assertEqual(w["past_u"][0].count_nonzero(), 0)
        torch.testing.assert_close(w["past_u"][6], w["q"][6].expand(8, 14))
        torch.testing.assert_close(w["past_u"][1], w["u"][0, :8])
        self.assertEqual(w["u"][0, :, 0].tolist(), list(range(1, 33)))
        self.assertEqual(times(41)[-1].tolist(), [10] * 9)
        self.assertEqual(times(10)[1].tolist(), [2] * 9)

    def test_reset_chain(self):
        z = torch.arange(6.0)[:, None, None, None].expand(6, 48, 24, 20)
        cases = {
            "q": torch.zeros(6, 14),
            "u": torch.randn(6, 24, 14),
            "stage": torch.arange(6) % 3,
            "z": torch.arange(6),
            "target": torch.tensor([1, 2, 2, 4, 5, 5]),
            "has_next": torch.tensor([True, True, False] * 2),
            "text_id": torch.arange(6),
        }
        b = reset_batch(z, cases, torch.tensor([3, 1, 5]), True)
        self.assertEqual(b["length"].tolist(), [24, 16, 8])
        self.assertEqual(b["seen"].long().sum(-1).tolist(), [2, 1, 0])
        self.assertEqual(b["has_past"].tolist(), [False, True, True])
        self.assertEqual(b["past_u"][0].count_nonzero(), 0)
        torch.testing.assert_close(b["past_u"][2], cases["u"][4, :8])
        self.assertEqual(b["past"][:, 0, 0, 0].tolist(), [3, 0, 4])
        self.assertEqual(int(b["remaining"].sum()), 0)

    def test_coverage_resume(self):
        for n in [17, 101, 632]:
            ids = order(n, n + 41, 115)
            self.assertEqual(sorted(ids[:n].tolist()), list(range(n)))
            torch.testing.assert_close(order(n, n + 41, 115)[23:], ids[23:])

    def test_distributed_sparse_pair_schedule(self):
        draws = []
        for rank in range(8):
            d = object.__new__(Data)
            d.world, d.rank, d.seed = 8, rank, 35
            d.train = torch.arange(27)
            d.resets = {
                "train/" + name: {"q": torch.zeros(n)}
                for name, n in (
                    ("keep", 53),
                    ("retry", 41),
                    ("pair", 230),
                    ("choice", 76),
                )
            }
            d._plans = {}
            plan = d.schedule(0, 129, 2, 1, 32)
            self.assertEqual(plan["choice"].shape, (5, 2))
            draws.append(plan["choice"])
        order = torch.stack(draws, 1).flatten()
        self.assertEqual(sorted(order[:76].tolist()), list(range(76)))


if __name__ == "__main__":
    unittest.main()
