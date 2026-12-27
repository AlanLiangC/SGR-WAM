"""Read the original 25 Hz RoboDojo HDF5s, keeping whole episodes together."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from XPolicyLab.utils.process_data import decode_image_bit

ARMS = ("left", "right")


def tip(pose):
    # ARX X5 tool transform in RoboDojo_AL/web/coin/arm.py. Poses are wxyz.
    w, x, y, z = pose[..., 3:].T
    axis = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], -1)
    return pose[..., :3] + 0.15757 * axis


def extract(path):
    with h5py.File(path, "r") as f:
        assert f["additional_info/frequency"][()] == 25

        def get(k):
            return np.stack([f[k.format(a)][:] for a in ARMS], axis=1).astype("f")

        grip = get("action/{}_ee_joint_states")[:, :, 0]
        pose = get("state/{}_ee_poses")
        xyz = np.stack([tip(pose[:, i]) for i in range(2)], axis=1)
        t, hand = np.argwhere(grip < 0.20)[0]
        release, other = np.argwhere(grip < 0.30)[-1]
        k = t + np.argmin(xyz[t : t + 15, hand, 2])
        up = k + np.flatnonzero(xyz[k:, hand, 2] > xyz[k, hand, 2] + 0.023)[0]
        frames = f["vision/cam_" + ARMS[hand] + "_wrist/colors"]

        def view(j):
            return decode_image_bit(frames[j])[144:400, 192:448].copy()

        return dict(
            id=int(path.stem.split("_")[-1]),
            instruction=f["instruction"][()].decode(),
            first0=view(up),
            first2=view(up - 2),
            first4=view(up - 4),
            first0_q=get("state/{}_arm_joint_states")[up].reshape(-1),
            head=decode_image_bit(f["vision/cam_head/colors"][0]),
            grip=grip[up, hand],
            hand=hand,
            other=other,
            up=up,
            pick=xyz[k, hand],
            place=xyz[release, other],
            grasp_pose=pose[k, hand],
            release_pose=pose[release, other],
            rise=xyz[up, hand, 2] - xyz[k, hand, 2],
            length=len(grip),
            future=xyz[min(up + 15, release), hand, 2] - xyz[k, hand, 2],
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(
            os.getenv("SGR_DATA", "/inspire/dataset/robodojo/v1/data/RoboDojo/deposit_coin/arx_x5/data")
        ),
    )
    parser.add_argument("--out", type=Path, default=Path("cache/demos.npz"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    paths = sorted(args.data.glob("episode_*.hdf5"))
    if args.limit is not None:
        if args.limit < 1:
            parser.error("Expected a positive number of demonstrations")
        paths = paths[: args.limit]
    if not paths:
        parser.error(f"no HDF5 episodes in {args.data}")
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(extract, paths))
    table = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **table)
    print("wrote", len(rows), "episodes to", args.out)
    print("instructions", np.unique(table["instruction"], return_counts=True))
    for k in ("pick", "place", "grip", "up", "rise", "future", "length"):
        print(k, np.percentile(table[k], [0, 25, 50, 75, 100], axis=0))
    print("transfer", np.sum(table["hand"] != table["other"]))


if __name__ == "__main__":
    main()
