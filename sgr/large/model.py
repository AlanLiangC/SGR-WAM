"""Layer constructor and frozen contact prior configuration."""

from dataclasses import dataclass

from torch import nn


@dataclass(frozen=True)
class Config:
    width: int = 512
    visual_layers: int = 4
    queries: int = 8
    slots: int = 3
    hidden: int = 1024
    layers: int = 16
    text_dim: int = 1024
    period: int = 8
    horizon: int = 24
    threshold: float = 0.55
    proprio_dropout: float = 0.4


def mlp(d, h, out):
    return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h), nn.SiLU(), nn.Linear(h, out))
