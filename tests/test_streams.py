"""CPU regression tests. No training data, network access or GPU required."""

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from sgr.streams import config, run_dir
from sgr.streams.flow import attention, error, mix
from sgr.streams.history import locate
from sgr.streams.report import aligned, paired
from sgr.streams.solver import (
    OneFlow,
    check_solver,
    repeat_stages,
    stages_cache,
)

OF = Path("cache/oneflow") / config("oneflow")["solver"]["revision"] / "src"


class StreamTests(unittest.TestCase):
    def test_isolation_and_budget(self):
        c = config("oneflow")
        check_solver(c)
        with self.assertRaises(ValueError):
            check_solver(dict(c, substeps=1, rolling_fraction=0.65))
        with self.assertRaises(ValueError):
            run_dir("../e2e")
        self.assertEqual(run_dir("oneflow").name, "e2e-oneflow")
        self.assertEqual(c["world"] * (c["ordinary"] + 2 * c["per_kind"]), 256)

    @unittest.skipUnless(
        importlib.util.find_spec("nomoswam"), "needs scripts/e2e_env.sh"
    )
    def test_complete_schedule(self):
        from sgr.streams.engine import Plan

        for name in ("oneflow",):
            p = Plan(config(name), [91752] * 8)
            self.assertEqual((p.full, p.total, p.batch), (3059, 6486, 256))
            self.assertEqual(p.eval, p.save)
            self.assertEqual(
                sorted(p.eval),
                [62, 368, 1133, 1898, 2663, 3427, 4192, 4957, 5722, 6486],
            )
            self.assertEqual(p.phase(368).name, "joint")
            self.assertGreater(p.learning_rates(368)["video"], 0)
            self.assertEqual(p.learning_rates(367)["video"], 0)

    def test_arbitrary_padding_is_invisible(self):
        b = 4
        u = torch.randn(b, 32, 14)
        length = torch.tensor([1, 8, 21, 32])
        eps = torch.randn_like(u)
        clocks = [torch.zeros(b, 1), torch.rand(b, 1), torch.ones(b, 1)]
        for clock in clocks:
            x, t, y, valid = mix(u, length, clock, eps)
            changed = u.clone()
            changed[~valid] = -12345
            second = mix(changed, length, clock, eps)
            for a, z in zip((x, t, y, valid), second, strict=True):
                self.assertTrue(torch.equal(a, z))
            v = y.clone()
            v[~valid] = 100
            self.assertFalse(error(v, y, valid).any())
            mask = attention(torch.ones(32, 37, dtype=torch.bool), valid)
            self.assertTrue(mask[:, :, :, :5].all())
            self.assertTrue(torch.equal(mask[:, 0, 1, 5:], valid))
            real = torch.tensor(
                [[False, False], [False, False], [True, False], [True, True]]
            )
            mask = torch.ones(47, 47, dtype=torch.bool)
            mask[15:, 5:15] = False
            m = attention(mask, valid, real)
            self.assertFalse(m[:, :, 15:, 5:15].any())
            self.assertFalse(m[2, :, :, 10:15].any())
            self.assertTrue(m[2, :, :15, 5:10].all())

    def test_batch_major_cache_not_interleaved_by_sample(self):
        x = torch.arange(3)[:, None, None]
        attn = torch.ones(32, 152, dtype=torch.bool)
        ctx, mask, keys, values, m = stages_cache((x, x, [x], [x], attn), 10)
        for field in (ctx, mask, keys[0], values[0]):
            self.assertEqual(field.flatten().tolist(), [0, 1, 2] * 10)
        self.assertIs(m, attn)
        self.assertEqual(repeat_stages(x[:1], 10).data_ptr(), x.data_ptr())

    def test_prefix_requires_a_unique_measured_match(self):
        q = np.arange(5)[:, None]
        actions = np.zeros((5 * 8, 14))
        self.assertEqual(locate(q, actions, q[-1], actions[-8:]), 4)
        q[-2] = q[-1]
        for obs in (q[0], q[-1], np.array([99])):
            with self.assertRaises(ValueError):
                locate(q, actions, obs, actions[:8])

    def test_paired_report_rejects_confounded_or_duplicate_starts(self):
        row = {
            "task": "test",
            "start": 12,
            "seed": 12,
            "instruction": "go",
            "limit": 64,
            "rgb": "first",
            "success": False,
        }
        base = {
            "verified": True,
            "total": 1,
            "panel": "heldout",
            "success": 0,
            "records": [row],
        }
        result = dict(base, success=1, records=[dict(row, success=True)])
        table = aligned({"r": base, "o": result})
        self.assertEqual(paired(table, "r", "o")["all"]["gains"], 1)
        for bad in (
            dict(result, verified=False),
            dict(result, records=[dict(row, rgb="other", success=True)]),
            dict(base, records=[row, row]),
        ):
            with self.assertRaises(ValueError):
                aligned({"r": base, "o": bad})


class TinyScheduler:
    num_train_timesteps = 1000

    def build_inference_schedule(self, num_inference_steps, device, dtype):
        t = torch.arange(10, 0, -1, device=device).to(dtype) * 100
        return t, torch.full_like(t, -0.1)

    @staticmethod
    def step(v, dt, x):
        return x + dt * v


@unittest.skipUnless(
    (OF / "oneflow_policy").is_dir(), "Optional pinned OneFlow dependency"
)
class OneFlowTests(unittest.TestCase):
    def test_upstream_alignment_multi_sample_and_gradients(self):
        self.enterContext(patch.object(sys, "path", [str(OF), *sys.path]))
        from oneflow_policy.backends.fastwam import BackendConfig, StreamingSampler

        scheduler = TinyScheduler()
        s = OneFlow(scheduler, "cpu")
        self.assertEqual(s.training_clock(torch.arange(10)).shape, (10, 1))
        torch.testing.assert_close(
            s.training_clock(torch.arange(10)).flatten(), s.times.float() / 1000
        )
        peers = [
            StreamingSampler(
                BackendConfig(
                    steps=10,
                    advance=8,
                    active_horizon=32,
                    active_dim=14,
                    expected_model_dtype="bfloat16",
                    protocol="robotwin50",
                )
            )
            for _ in range(3)
        ]
        obs = torch.tensor([0.1, 0.7, -0.4])[:, None, None]
        learnable = torch.tensor(0.3, requires_grad=True)
        sizes = []

        def predict(x, t):
            sizes.append(len(x))
            return x.float() * learnable + t[:, None] + repeat_stages(obs, len(x) // 3)

        buf = None
        for j in range(4):
            obs = obs + 0.09
            fresh = torch.randn(
                3, 32, 14, generator=torch.Generator().manual_seed(431 + j)
            )
            buf = s.advance(predict, buf, fresh)
            for i, peer in enumerate(peers):

                def single(x, t, i=i, obs=obs):
                    return (
                        x.bfloat16().float() * learnable
                        + t.float()[:, None, None] / 1000
                        + obs[i]
                    )

                peer.sample(
                    fresh[i : i + 1].bfloat16(), s.times, s.deltas, single, scheduler
                )
                self.assertTrue(torch.equal(buf[i], peer.history[:, 0]))
            if j < 3:
                buf = buf.detach()
        self.assertEqual(sizes, [3] * 10 + [30] * 3)
        s.endpoint(buf).float().square().mean().backward()
        self.assertTrue(torch.isfinite(learnable.grad) and learnable.grad.abs() > 0)
