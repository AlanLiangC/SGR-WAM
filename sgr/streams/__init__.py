"""Independent SGR-WAM experiments with a shared FastWAM initialization and data split."""

from pathlib import Path

from ..e2e import read

CONF = Path("configs/streams.json")
SHARED = Path("cache/streams")
NAMES = ("react", "oneflow")


def config(name):
    c = read(CONF)
    architectures = c.pop("architectures")
    if name not in NAMES or set(architectures) != set(NAMES):
        raise ValueError("Expected a single architecture: react or oneflow")
    c["architecture"] = name
    c["solver"] = architectures[name]
    return c


def run_dir(name):
    if name not in NAMES:
        raise ValueError("Unrecognized experiment")
    return Path("runs") / ("e2e-" + name)
