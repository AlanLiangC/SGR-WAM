"""Sim-only data collection and diagnostics, never imported by the policy server."""

import copy
import math

import numpy as np


def random_scene(template, index):
    # Use the asset metadata of the standard scene. Replace ALL task poses.
    # Four trials per independent training scene: 2 contacts x 2 choices.
    rng = np.random.default_rng(710_000 + index // 4)
    layout = copy.deepcopy(template)
    side = rng.choice([-1, 1])
    bx, by = side * rng.uniform(0.3, 0.4), rng.uniform(-0.2, -0.15)
    while True:
        x, y = rng.uniform(-0.43, 0.43), rng.uniform(-0.2, -0.05)
        if math.hypot(x - bx, y - by) > 0.185:
            break
    a, b = np.deg2rad(rng.uniform([-30, -15], [30, 15])) / 2
    bank = layout["Geometry"]["piggy_bank"][0]
    stand = layout["Geometry"]["vertical_coin_stand"][0]
    coin = layout["Rigid"]["coin"][0]
    bank["default_pos"][:2] = [float(bx), float(by)]
    # Native assets have a small horizontal tilt at rest.
    bb = b + side * np.pi / 4
    bank["default_ori"] = [
        math.cos(bb) * math.cos(0.003745),
        math.sin(bb) * math.sin(0.003745),
        -math.cos(bb) * math.sin(0.003745),
        math.sin(bb) * math.cos(0.003745),
    ]
    for obj in (stand, coin):
        obj["default_pos"][:2] = [float(x), float(y)]
    stand["default_ori"] = [math.cos(a), 0.0, 0.0, math.sin(a)]
    coin["default_ori"] = (np.array([-math.sin(a)] * 2 + [math.cos(a)] * 2) / math.sqrt(2)).tolist()
    return layout


def collect(env, opts):
    from sgr.collection import episodes

    episodes(env, opts)


def evaluate(env, opts):
    from sgr.evaluation import episodes

    episodes(env, opts)
