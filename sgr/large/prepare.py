"""Validate every released ALOHA trajectory and build non-overlapping observation indices."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..robotwin.dataset import entries

PERIOD = 8
HORIZON = 24
SHAPE = (48, 24, 20)
CACHE_KEY = "8616c368cc42b6c6169292d323e905379e8f9d9df43a007fa057d0771c95415a"


def latent_root():
    return Path(
        os.environ.get(
            "SGR_WAN_CACHE",
            Path(__file__).resolve().parents[3]
            / "NomosWAM"
            / ".runtime"
            / "robotwin-wam"
            / CACHE_KEY,
        )
    ).resolve()


def latent_file(root, i):
    return root / f"{i // 1000:03}" / f"{i:05}.bin"


def windows(q, a):
    if (
        not len(q)
        or q.shape != a.shape
        or q.shape[1:] != (14,)
        or not np.isfinite(q).all()
        or not np.isfinite(a).all()
        or not np.allclose(q[1:], a[:-1], rtol=0, atol=1e-5)
    ):
        raise ValueError("Action and target alignment failed")
    t = np.arange(0, len(a), PERIOD)
    valid = np.minimum(len(a) - t, HORIZON)
    u = a[np.minimum(t[:, None] + np.arange(HORIZON), len(a) - 1)]
    # The jaw trajectory can mark entry into the final close. It cannot label lift.
    jaw = q[:, 6::7].min(1)
    reached = np.flatnonzero(jaw < 0.25)
    begin = len(q)
    if len(reached):
        begin = int(reached[0])
        while begin > 1 and jaw[begin - 1] - jaw[begin] > 1e-4:
            begin -= 1
    return q[t], u, valid, (t >= begin).astype(int)


def controls(job):
    import pyarrow.parquet as pq

    src, cache, ep = job
    i = ep["number"]
    n = ep["size"]
    f = src / "data" / f"chunk-{i // 1000:03}" / f"episode_{i:06}.parquet"
    cols = ["observation.state", "action", "episode_index", "frame_index"]
    rows = pq.read_table(f, columns=cols, use_threads=False)
    if not (
        np.array_equal(rows[cols[3]].to_numpy(), np.arange(n))
        and np.array_equal(rows[cols[2]].to_numpy(), np.full(n, i))
    ):
        raise ValueError(f"Discontinuous episode {i}")
    q, a = (np.asarray(rows[k].to_pylist(), np.float32) for k in cols[:2])
    x, u, valid, phase = windows(q, a)
    data = latent_file(cache, i).read_bytes()
    if len(data) != len(x) * 2 * np.prod(SHAPE):
        raise ValueError(f"Wrong latent length {i}")
    return np.column_stack([x, u.reshape(len(x), -1), valid, phase]).astype(
        np.float32
    ), hashlib.sha256(data).hexdigest()


def build(dest, workers):
    import pyarrow as pa

    pa.set_cpu_count(1)
    root = Path(os.environ["ROBOTWIN_DATA"])
    sim = Path(os.environ["ROBOTWIN_ROOT"])
    cache = latent_root()
    names = sorted(
        p.stem for p in (sim / "description/task_instruction").glob("*.json")
    )
    # entries verifies the release templates for both partitions. All episodes train here.
    eps = list(entries(root, sim, names, 549, 1))
    if (
        len(names) != 50
        or len(eps) != 27500
        or any(e["number"] != i for i, e in enumerate(eps))
    ):
        raise ValueError("Expected the complete 50-task release")
    sentences = {}
    episodes = []
    offset = 0
    dest.mkdir(exist_ok=True, parents=True)
    count = sum((ep["size"] + PERIOD - 1) // PERIOD for ep in eps)
    array = np.lib.format.open_memmap(
        dest / "controls.part.npy",
        "w+",
        dtype=np.float32,
        shape=(count, 14 * (HORIZON + 1) + 2),
    )
    sum_q = np.zeros(14)
    sum_q2 = np.zeros(14)
    sum_d = np.zeros(14)
    lo = np.full(14, np.inf)
    hi = -lo
    print(f"Verifying {len(eps)} episodes and {count} latent windows", flush=True)
    with (
        ThreadPoolExecutor(workers) as pool,
        (root / "meta/episodes.jsonl").open() as lines,
    ):
        jobs = pool.map(controls, ((root, cache, ep) for ep in eps))
        for i, (ep, (rows, sha), line) in enumerate(zip(eps, jobs, lines, strict=True)):
            n = len(rows)
            array[offset : offset + n] = rows
            q = rows[:, :14].astype(float)
            a = rows[:, 14:-2].reshape(n, HORIZON, 14)
            sum_q += q.sum(0)
            sum_q2 += (q * q).sum(0)
            sum_d += ((a - q[:, None]) ** 2).sum((0, 1))
            lo = np.minimum(lo, a.min((0, 1)))
            hi = np.maximum(hi, a.max((0, 1)))
            tasks = json.loads(line)["tasks"]
            texts = []
            for prompt in (tasks[0], tasks[len(tasks) // 2]):
                text = " ".join(prompt.split())
                texts.append(sentences.setdefault(text, len(sentences)))
            episodes.append(
                dict(
                    id=i,
                    task=ep["task"],
                    text=texts,
                    start=offset,
                    n=n,
                    frames=ep["size"],
                    sha256=sha,
                )
            )
            offset += n
            if (i + 1) % 1000 == 0:
                print(i + 1, offset, flush=True)
    if offset != count or sum(e["frames"] for e in episodes) != 6075103:
        raise ValueError("Incomplete release")
    array.flush()
    del array
    (dest / "controls.part.npy").replace(dest / "controls.npy")
    mean = sum_q / count
    stats = dict(
        q_mean=mean.tolist(),
        q_std=np.sqrt(np.maximum(sum_q2 / count - mean**2, 0)).clip(0.05).tolist(),
        low=lo.tolist(),
        high=hi.tolist(),
        scale=np.sqrt(sum_d / (count * HORIZON)).clip(0.03).tolist(),
    )
    meta = dict(
        tasks=names,
        episodes=episodes,
        sentences=list(sentences),
        stats=stats,
        n=count,
        frames=sum(e["frames"] for e in episodes),
        period=PERIOD,
        horizon=HORIZON,
        latent_shape=SHAPE,
        control_sha256=hashlib.file_digest(
            (dest / "controls.npy").open("rb"), "sha256"
        ).hexdigest(),
    )
    path = dest / "index.partial"
    path.write_text(json.dumps(meta, allow_nan=False, ensure_ascii=False))
    path.replace(dest / "index.json")
    print("Complete", count, "windows", len(sentences), "sentences", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path("cache/rt50"))
    p.add_argument("--workers", type=int, default=32)
    args = p.parse_args()
    build(args.base, args.workers)
