"""Temporary CPU-only integration test. The random network is never installed in the workspace."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from client_server.ws import WsModelClient
from XPolicyLab.utils.process_data import encode_image_bit, pack_robot_state
from sgr.general.data import Windows
from sgr.general.model import Config, WAM
from sgr.general.observations import CAMERAS, joint_action, robot
from sgr.general.policy import digest, export


def check(data, folder):
    dataset = Windows(data, "train", "taught")
    row = dataset[0]
    instruction = dataset.meta["sentences"][
        dataset.meta["episodes"][dataset.refs[0][0]]["text"]
    ]
    observation = dict(
        env_idx=0, state=joint_action(row["q"].numpy()), instruction=instruction
    )
    cfg = dict(
        benchmark="RoboDojo",
        task=row["task"],
        seed=1,
        suite="arx_x5",
        policy="sgr_general",
    )
    net = WAM(
        Config(dataset.meta["text_dim"], dataset.meta["horizon"]), dataset.meta["stats"]
    )
    export(
        folder,
        net,
        dataset.meta,
        dataset.vectors,
        mode="joint",
        step=1,
        data_hash=digest(data / "index.json"),
    )
    (folder / "config.json").write_text(json.dumps(cfg))
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        SGR_WAM_CHECKPOINT=str(folder),
        EVAL_WEB_DIR=str(folder),
    )
    py = Path(os.environ["R"]) / "vla/bin/python"
    server = subprocess.Popen(
        [py, "-u", "-m", "web.policy"], cwd=env["DOJO_ROOT"], env=env
    )
    try:
        deadline = time.monotonic() + 90
        while not (folder / "port.json").exists():
            if server.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("Policy server did not start")
            time.sleep(0.1)
        port = json.loads((folder / "port.json").read_text())
        rpc = WsModelClient(
            url=f"ws://127.0.0.1:{port}", evaluation_id="sgr-smoke", trial_id="smoke"
        )
        try:
            for encoded in [False, True]:
                rpc.call("reset")
                observation["vision"] = {
                    c: {"color": encode_image_bit(x.numpy()) if encoded else x.numpy()}
                    for c, x in zip(CAMERAS, row["rgb"], strict=True)
                }
                for _ in range(7):
                    rpc.call("update_obs", obs=observation)
                    actions = rpc.call("get_action")
                    assert len(actions) == 1
                    q = pack_robot_state({"state": actions[0]}, "joint", robot())
                    assert q.shape == row["q"].shape and np.isfinite(q).all()
        finally:
            rpc.close()
        events = json.loads((folder / "decisions.json").read_text())
        assert [(x["episode"], x["step"]) for x in events] == [
            (1, 0),
            (1, 6),
            (2, 0),
            (2, 6),
        ]
        assert all(
            len(x["scores"]) == 4 and x["selected"] == np.argmax(x["scores"])
            for x in events
        )
        print(
            "Passed independent WebSocket inference, RGB and JPEG, two resets, four decisions."
        )
    finally:
        server.terminate()
        try:
            server.wait(timeout=8)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="sgr-rpc-") as tmp:
        check(args.data, Path(tmp))
