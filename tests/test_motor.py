"""Check that inactive feature skipping never changes a command."""

import numpy as np
import pytest
import torch

from sgr.motor import CAMERAS, Motor, load_motor


@pytest.mark.parametrize("relay, retry", [(False, False), (True, True), (False, True)])
def test_inactive_outputs(relay, retry):
    torch.set_num_threads(1)
    rng = np.random.default_rng(28)
    base = load_motor()
    fast, original = Motor(base), Motor(base)
    original.motion_only = base
    for m in (fast, original):
        # Two valid plans without relying on the initial camera localization.
        m.memory[0, :8] = torch.tensor(
            [19, -0.35 if relay else 0.25, -0.12, 0.02, 0.35, -0.17, 0.08, 1]
        )
        m.memory[0, 27] = float(relay)
    obs = {
        "vision": {k: {"color": rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)} for k in CAMERAS},
        "state": {k + "_arm_joint_state": rng.standard_normal(6) for k in ("left", "right")},
    }
    for i in range(19, 300):
        if retry and fast.phase == fast.boundary and not fast.retried:
            fast.retry()
            original.retry()
        a = fast.act(obs)
        b = original.act(obs)
        np.testing.assert_array_equal(a, b, err_msg=f"step {i}")
        torch.testing.assert_close(fast.memory, original.memory, atol=0, rtol=0)
    assert fast.retried == retry
    assert fast.phase >= 294
