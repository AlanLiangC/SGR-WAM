"""Full RoboTwin 2.0 evaluation for the published OneFlow model."""

from ..e2e import RUN, read, write
from ..feedback import manifest_hash

ROOT = (RUN / "robotwin50").resolve()
SUITES = ("demo_clean", "demo_randomized")
SOURCE = "8f97cdb39fe54589"
TRIALS = 100
TOTAL = 50 * len(SUITES) * TRIALS


def key(case):
    return f"{case['suite']}/{case['task']}/{case['trial']:03d}"


def validate(cases, tasks):
    """Use only the archived scene identity. No actions or results are imported."""
    expected = {(s, t, i) for s in SUITES for t in tasks for i in range(TRIALS)}
    if len(expected) != TOTAL or len(cases) != TOTAL:
        raise ValueError("Expected 50 tasks x 2 suites x 100 starts")
    for c in cases:
        token = c["suite"], c["task"], c["trial"]
        if token not in expected:
            raise ValueError(f"Repeated or foreign case {token}")
        expected.remove(token)
        start = 4_300_000 + c["trial"] * 100
        if (
            not start <= c["scene_seed"] < start + 100
            or len(bytes.fromhex(c["initial_hash"])) != 32
            or not c["instruction"].strip()
            or not 0 < c["limit"] <= 5000
        ):
            raise ValueError(f"Invalid scene {token}")
    if expected:
        raise ValueError("Incomplete panel")


def panel():
    data = read(ROOT / "panel.json")
    pin = read(RUN / "models/best/policy.json")
    signature = data.pop("id")
    if (
        signature != manifest_hash(data)
        or data["model"] != pin
        or data["source"] != SOURCE
        or data["protocol"] != "sgr-robotwin50-v1"
    ):
        raise ValueError("Scene manifest or policy changed")
    validate(data["cases"], pin["tasks"])
    return signature, data["cases"]


def prepare():
    from nomoswam.orchestration import store
    from ..deploy import descriptor

    info = descriptor()
    if info != read(RUN / "models/best/policy.json"):
        raise ValueError("Run publish before starting an evaluation")
    if (ROOT / "panel.json").exists():
        return panel()
    job = store.job(SOURCE)
    if not all(
        job[k] == v
        for k, v in dict(
            state="completed",
            done=TOTAL,
            total=TOTAL,
            trials=TRIALS,
            benchmark="robotwin",
            instruction="unseen",
            seed=42,
            preset="full",
        ).items()
    ):
        raise ValueError("Incompatible expert-approved scene archive")
    fields = (
        "suite",
        "task",
        "trial",
        "scene_seed",
        "initial_hash",
        "instruction",
        "limit",
    )
    cases = sorted(({k: r[k] for k in fields} for r in store.episodes(SOURCE)), key=key)
    validate(cases, info["tasks"])
    data = dict(
        protocol="sgr-robotwin50-v1",
        source=SOURCE,
        seed=42,
        language="unseen",
        model=info,
        cases=cases,
    )
    write(ROOT / "panel.json", dict(data, id=manifest_hash(data)))
    return panel()
