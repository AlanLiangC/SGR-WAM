import numpy as np
import pytest

from sgr.report import paired
from sgr.transfer_report import progression, check_step


def test_paired():
    gain = paired([0, 0, 0, 1], [1, 1, 1, 1])
    assert gain["gain"] == 3 and gain["loss"] == 0 and gain["difference"] == 0.75
    assert gain["sign_p"] == 0.25
    neutral = paired([0, 1], [0, 1])
    assert neutral["interval_95"] == [0, 0] and neutral["sign_p"] == 1


def test_step_replay():
    xyz = np.zeros((8, 2, 3))
    xyz[:, 0, 2] = [0.28, 0.30, 0.22, 0.26, 0.2, 0.21, 0.216, 0.226]
    cmd = np.ones((8, 2, 7))
    assert check_step(xyz, cmd) == (None, None)
    cmd[2:, 0, -1] = 0.12
    assert check_step(xyz, cmd) == (7, 0)


def test_motion_needs_new_observation_before_reopening():
    xy = np.column_stack((np.arange(80) * 0.004, np.zeros(80)))
    dz = np.zeros(len(xy))
    grip = np.zeros(len(xy))

    def test(queries):
        return progression(dz, xy, grip, queries, np.array([1, 0]), 8)

    info = test([0, 24, 48, 72])
    assert info["closed_until"] == 68
    assert info["requery_travel"] and info["strict_toward_bank"]
    assert info["post_query_mm"] == pytest.approx(176.0)
    dz[27] = 0.02
    assert test([0, 24])["requery_travel"] and not test([0, 24])["strict_toward_bank"]
    grip[23] = 1
    assert not test([0, 24])["requery_travel"]
    assert test([0, 24])["new_query"] is None
