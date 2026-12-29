"""An isolated policy process. Each simulator gets its own history and random stream."""

import argparse
import time
from multiprocessing.connection import Connection, wait
from pathlib import Path

import numpy as np
import torch

from .foundation import BASE, Prior


class Release:
    def __init__(self, shared=None):
        self.prior = Prior(shared.prior if shared is not None else None)

    def reset(self, prompt):
        self.prior.reset(prompt)
        self.step = 0
        return BASE

    @torch.inference_mode()
    def propose(self, rgb, q):
        begin = time.monotonic()
        action, fresh = self.prior.next(rgb, q, self.step)
        event = {
            "step": self.step,
            "proposed": fresh,
            "retry": False,
            "euler_steps": 10 if fresh else 0,
            "latency_ms": 1000 * (time.monotonic() - begin),
        }
        self.step += 8
        return action, event


def serve(handles, model):
    channels = [Connection(h) for h in handles]
    policies = {}
    shared = None
    try:
        for ch in channels:
            if model:
                from .reactive import Reactive

                policy = Reactive(model, shared)
            else:
                policy = Release(shared)
            policies[ch] = policy
            shared = policy
        while policies:
            for ch in wait(list(policies)):
                try:
                    msg = ch.recv()
                except EOFError:
                    msg = None
                if msg is None:
                    del policies[ch]
                    continue
                policy = policies[ch]
                if isinstance(msg, str):
                    result = policy.reset(msg)
                else:
                    rgb, q = msg
                    if len(rgb) != 3 or q.shape != (14,) or not np.isfinite(q).all():
                        raise ValueError("Invalid observation")
                    result = policy.propose(rgb, q)
                ch.send(result)
    finally:
        for ch in channels:
            ch.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path)
    parser.add_argument("--fd", type=int, nargs="+", required=True)
    args = parser.parse_args()
    serve(args.fd, args.model)
