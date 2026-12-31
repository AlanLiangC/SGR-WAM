"""Compile witnessed clean prefixes. Only pre-fork commands can enter a decision."""

from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from ..e2e import RECOVERY, digest, read, write
from ..e2e.prepare import groups
from ..feedback.data import fold, visual
from ..large.vision import load_encoder, unpack
from . import SHARED

HISTORY = SHARED / "history.safetensors"
STAMP = HISTORY.with_suffix(".json")
PHYSICAL = RECOVERY.with_name("physical.json")
ARCHIVE = Path("runs/generalization/harvest")


def locate(q, commands, observed, nominal):
    """Match both the sensor reading and the observed outgoing chunk, without guessing."""
    ids = np.flatnonzero((q == observed).all(axis=1))
    hits = [int(i) for i in ids if np.array_equal(commands[i * 8 : i * 8 + 8], nominal)]
    if len(hits) != 1 or hits[0] < 3:
        raise ValueError("Incomplete or ambiguous decision prefix")
    return hits[0]


def check_history():
    m = read(STAMP)
    if (
        m["source"] != digest(RECOVERY)
        or m["origin"] != digest(PHYSICAL)
        or m["sha256"] != digest(HISTORY)
        or m["compiler"] != digest(__file__)
    ):
        raise ValueError("Changed fork histories, rebuild and recheck both experiments")
    return m


@torch.no_grad()
def build():
    if STAMP.is_file():
        return check_history()
    meta = read(RECOVERY.with_suffix(".json"))
    src = read(PHYSICAL)
    if (
        digest(RECOVERY) != meta["sha256"]
        or src["sha256"] != meta["inputs"]["physical.safetensors"]
        or src["tasks"] != meta["tasks"]
    ):
        raise ValueError("Wrong intervention source")
    bank = load_file(RECOVERY)
    encoder = load_encoder("cuda")
    output, info = {}, {}
    frames, measurements, commands, cache = [], [], [], {}
    for subset in ("train", "val"):
        c = groups(bank, subset, "choice")
        first, length = [], []
        max_error = 0.0
        for k in range(len(c["q"])):
            task = meta["tasks"][int(c["task"][k])]
            start = int(c["start"][k])
            key = f"expert/{task}/{start}"
            if fold(start) != subset:
                raise ValueError("Fork assigned to wrong split")
            if key not in cache:
                folder = ARCHIVE / key
                row = read(folder / "control.json")
                archive = folder / "data.npz"
                if (
                    src["sources"][key] != digest(folder / "control.json")
                    or digest(archive) != row["archive"]
                    or (task, start) != (row["task"], row["start"])
                    or not row["native"]
                ):
                    raise ValueError(f"Unverified {key}")
                with np.load(archive) as f:
                    q, u, images = f["clean_q"], f["commands"], f["clean_rgb"]
                if (
                    len(q) != len(images)
                    or row["normal_steps"] != len(u)
                    or len(q) != (len(u) + 7) // 8
                ):
                    raise ValueError(f"Unaligned observation times in {key}")
                cache[key] = len(frames), q, u
                frames.extend(images)
                measurements.append(q)
                commands.append(
                    u[np.minimum(np.arange(len(q) * 8), len(u) - 1)].reshape(
                        len(q), 8, 14
                    )
                )
            base, q, u = cache[key]
            i = locate(q, u, c["q"][k].numpy(), c["nominal"][k].numpy())
            # Sensors and target commands are distinct. Preserve both, even when
            # the simulated actuator undershoots slightly on its way to the fork.
            err = float(np.max(np.abs(q[1 : i + 1] - u[7 : 8 * i : 8])))
            if not np.isfinite(err) or err >= 0.005:
                raise ValueError(f"Check command alignment for {key} ({err})")
            max_error = max(max_error, err)
            first.append(base)
            length.append(i)
        output[subset + "/first"] = torch.tensor(first)
        output[subset + "/length"] = torch.tensor(length)
        info[subset] = dict(
            n=len(first),
            scenes=len(set(first)),
            shortest=min(length),
            longest=max(length),
            max_tracking_error=max_error,
        )

    output["q"] = torch.from_numpy(np.concatenate(measurements))
    output["u"] = torch.from_numpy(np.concatenate(commands))
    output["z"] = torch.cat(
        [visual(encoder, frames[j : j + 16]) for j in range(0, len(frames), 16)]
    )
    for subset in ("train", "val"):
        c = groups(bank, subset, "choice")
        ix = output[subset + "/first"] + output[subset + "/length"]
        if not torch.equal(output["q"][ix], c["q"]) or not torch.equal(
            output["u"][ix], c["nominal"]
        ):
            raise ValueError("Decision endpoint changed")
        delta = (
            unpack(output["z"][ix]).float()
            - unpack(bank["latents"][c["intact"]]).float()
        )
        info[subset]["endpoint_mae"] = float(delta.abs().mean())
        if (
            not torch.isfinite(delta).all()
            or delta.abs().mean((1, 2, 3)).max() > 0.0001
        ):
            raise ValueError(f"Different intact endpoint in {subset}: {info[subset]}")
    HISTORY.parent.mkdir(exist_ok=True, parents=True)
    tmp = HISTORY.with_suffix(".partial")
    save_file(output, tmp)
    tmp.replace(HISTORY)
    write(
        STAMP,
        dict(
            source=meta["sha256"],
            origin=digest(PHYSICAL),
            frames=len(frames),
            compiler=digest(__file__),
            sha256=digest(HISTORY),
            folds=info,
        ),
    )
    return check_history()


if __name__ == "__main__":
    print(build()["folds"])
