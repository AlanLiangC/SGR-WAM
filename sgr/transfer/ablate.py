"""Diagnostic worker only. State labels are deliberately unavailable to deployed policies."""

import sys
from dataclasses import replace
from multiprocessing.connection import Connection
from pathlib import Path

import torch
from ..large.policy import Policy


class Diagnostic(Policy):
    def condition(self, p):
        if self.treatment == "masked":
            return torch.zeros_like(p)
        if self.treatment == "oracle" and self.step == 0:
            return torch.full_like(p, float(self.success))
        return p

    def start(self, key):
        self.treatment, branch, prompt = key.split("|", 2)
        self.success = branch == "normal"
        # Keep all three trained prompt projections. Only cap the live pointer.
        self.net.cfg = replace(
            self.net.cfg, slots=2 if self.treatment == "cap" else self.info["config"]["slots"]
        )
        digest = self.reset(prompt)
        if self.treatment == "oracle":
            self.slot = 1
        return digest


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    net = Diagnostic(Path(sys.argv[2]))
    with Connection(int(sys.argv[1])) as channel:
        while True:
            request = channel.recv()
            if request is None:
                break
            channel.send(
                net.start(request)
                if isinstance(request, str)
                else net.propose(*request)
            )
