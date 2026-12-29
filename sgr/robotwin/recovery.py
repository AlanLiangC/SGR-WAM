"""Branch from measured contact states. A retry is a target only after official task success."""

import numpy as np

from .scene import heights, observe, restore, save, sha, state


def closing(commands):
    jaw = commands[:, 6::7]
    active = jaw.min(0) < 0.1
    if not active.any():
        raise ValueError("No closing motion")
    level = jaw[:, active].max(1)
    end = int(np.flatnonzero(level < 0.05)[0])
    start = end
    while start and level[start - 1] > level[start] + 1e-4:
        start -= 1
    return start, end, np.flatnonzero(active) * 7 + 6


def execute(env, actions):
    for a in actions:
        env.take_action(a, action_type="qpos")
        if env.eval_success:
            raise ValueError("Intervention starts after task success")


def segment(env, root, name, snapshot, base, actions):
    restore(env, snapshot)
    frames = []
    for i, a in enumerate(actions):
        if i % 4 == 0:
            frames.append((i, *observe(env), heights(env) - base))
        env.take_action(a, action_type="qpos")
        if env.eval_success:
            break
    n = i + 1
    frames.append((n, *observe(env), heights(env) - base))
    times, rgb, q, dz = map(np.stack, zip(*frames))
    np.savez(
        root / (name + ".npz"), times=times, rgb=rgb, q=q, dz=dz, action=actions[:n]
    )
    ok = bool(env.eval_success)
    verified = bool(
        ok and name.endswith("_retry") and dz[0].max() < 0.01 and dz[-1].max() >= 0.03
    )
    print(name, n, ok, verified, dz[0].max(), dz[-1].max(), flush=True)
    return dict(
        initial_sha256=sha(snapshot[0]),
        steps=n,
        success=ok,
        teacher=verified,
        terminal_dz=float(dz[-1].max()),
    )


def interventions(
    env, root, start, initial, demo, commands, record, *, open_wide=False
):
    begin, closed, cols = closing(commands)
    # Randomization is a deterministic offset in the approach to a demonstrated close.
    anchor = max(0, begin - 3 - record["seed"] % 4)
    boundary = min(closed + 3, len(demo["action"]) - 2)
    cut = min(boundary + 4, len(demo["action"]) - 1)
    if not (0 < anchor < begin < boundary < cut):
        raise ValueError("No distinct grasp boundary")
    restore(env, start)
    base = heights(env)
    execute(env, commands[:anchor])
    before = state(env)
    execute(env, commands[anchor:boundary])
    normal = state(env)
    opened = commands.copy()
    opened[anchor:, cols] = 1.0 if open_wide else commands[anchor - 1, cols]
    restore(env, before)
    execute(env, opened[anchor:boundary])
    empty = state(env)
    execute(env, opened[boundary:cut])
    failed = state(env)

    # Re-approach along the reversed failed motion, then execute the demonstrated close and lift.
    def retry(t):
        return np.concatenate([opened[t - 2 : begin - 1 : -1], commands[begin:]])

    cases = {}
    for name, snap, act in [
        ("normal_continue", normal, commands[boundary:]),
        ("miss_continue", failed, opened[cut:]),
        ("miss_retry", failed, retry(cut)),
        ("open_retry", empty, retry(boundary)),
    ]:
        cases[name] = segment(env, root, name, snap, base, act)
    save(
        root / "reset.json",
        dict(
            anchor=anchor,
            open_wide=open_wide,
            begin=begin,
            boundary=boundary,
            cut=cut,
            source=record["trace_sha256"],
            cases=cases,
        ),
    )


def slip(env, actions):
    """Suppress robot contacts only during the expert prefix, then restore all filters."""
    arms = {env.robot.left_entity, env.robot.right_entity}
    shapes = [
        (s, list(s.get_collision_groups()))
        for arm in arms
        for link in arm.get_links()
        for s in link.get_collision_shapes()
    ]
    if not shapes:
        raise ValueError("No robot collisions to disable")
    try:
        for s, group in shapes:
            s.set_collision_groups([0, 0, group[2], group[3]])
        execute(env, actions)
    finally:
        for s, group in shapes:
            s.set_collision_groups(group)
    if any(list(s.get_collision_groups()) != group for s, group in shapes):
        raise ValueError("Failed to restore contact filters")
