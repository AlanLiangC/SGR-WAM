"""An isolated SGR worker. Only consumes the prompt, three images and 14 joint targets."""

import sys
import json
from multiprocessing.connection import Connection
from pathlib import Path

import torch

from ..policy import Bundle, Policy


def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    channel = Connection(int(sys.argv[1]))
    path = Path(sys.argv[2])
    if json.loads((path / "policy.json").read_text())["format"] in (
        "sgr-rt50-v1",
        "sgr-rt50-v2",
    ):
        from ..large.policy import serve

        return serve(channel, path)
    bundle = Bundle(Path(sys.argv[2]), "cuda:0")
    if bundle.info.get("benchmark") != "robotwin2":
        raise ValueError("Expected an SGR-WAM ALOHA checkpoint")
    policy = None
    try:
        while True:
            payload = channel.recv()
            if payload is None:
                break
            if isinstance(payload, str):
                policy = Policy(bundle, seed=0)
                prompt = payload
                bundle.instruction(prompt)
                channel.send(bundle.info["weights_sha256"])
                continue
            if isinstance(payload, dict):
                # Read-only diagnostic. Do not advance the pointer, flow or RNG.
                with torch.inference_mode():
                    net = bundle.net
                    goal = bundle.instruction(prompt).goals[:, 1]
                    x = torch.as_tensor(payload["lift"][None], device=bundle.device)
                    z = net.bottleneck(net.visual_tokens(x), goal)
                    channel.send(float(net.progress(z, goal).sigmoid().item()))
                continue
            channel.send(policy.propose(*payload, prompt))
    finally:
        channel.close()


if __name__ == "__main__":
    main()
