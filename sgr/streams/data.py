"""Additional clean pre-fork context, joined to the original checked data by row."""

import torch
from safetensors.torch import load_file

from ..e2e.data import Data as Demonstrations
from ..large.vision import unpack
from .history import HISTORY


class Data(Demonstrations):
    def __init__(self, rank, world, seed, device):
        super().__init__(rank, world, seed)
        a = load_file(HISTORY)
        self.tracks = {
            "z": unpack(a["z"]).to(device),
            "q": a["q"].to(device),
            "u": a["u"].to(device),
        }
        for subset in ("train", "val"):
            c = self.resets[subset + "/choice"]
            first = c["first"] = a[subset + "/first"]
            length = c["ticks"] = a[subset + "/length"]
            if not (
                (length >= 3).all()
                and (first >= 0).all()
                and torch.equal(a["q"][first + length], c["q"])
                and torch.equal(a["u"][first + length], c["nominal"])
                and torch.equal(self.tokens["pooled"][c["text_id"]], c["language"])
            ):
                raise ValueError(f"Wrong fork prefix or prompt in {subset}")
        # An ordinary 4-tick segment must never cross a reset or straddle a split.
        rows = torch.arange(3, len(self.table["train"]))
        starts = self.table["task_start"].unfold(0, 4, 1)
        ok = (
            ~starts[:, 1:].any(1)
            & ~self.table["train"][rows]
            & (self.table["length"][rows] == 32)
        )
        self.segments = rows[ok]
        starts = torch.where(
            self.table["task_start"], torch.arange(len(self.table["train"])), 0
        )
        self.origin = starts.cummax(0).values
        if not len(self.segments):
            raise ValueError("Missing validation sequences")
