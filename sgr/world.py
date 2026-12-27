"""Small action-conditioned model of one physical event.

For a fixed task and two possible skills the last linear layer is equivalent
to two action embeddings dotted with a shared visual representation. An
unobserved outcome is never used as a negative.
"""

from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn

CARRY, RETRY = 0, 1
ACTIONS = ("carry", "retry")


class OutcomeModel(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import resnet18

        cnn = resnet18(weights=None)
        self.features = nn.Sequential(
            cnn.conv1, cnn.bn1, cnn.relu, cnn.maxpool, cnn.layer1, nn.AdaptiveAvgPool2d(4), nn.Flatten()
        )
        self.features.requires_grad_(False)
        self.readout = nn.Linear(64 * 4 * 4, len(ACTIONS))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def initialize(self, weights):
        from torchvision.models import resnet18

        model = resnet18(weights=None)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.features.load_state_dict(nn.Sequential(*list(model.children())[:5]).state_dict())
        return self.eval()

    def encode(self, x):
        # A 128px wrist view centred on the jaws, identical online and offline.
        x = x[:, 64:192, 64:192].permute(0, 3, 1, 2).float() / 255.0
        return self.features((x - self.mean) / self.std)

    def forward(self, x):
        return self.readout(self.encode(x))

    @torch.inference_mode()
    def predict(self, crop):
        x = torch.from_numpy(np.ascontiguousarray(crop[None])).to(self.mean.device)
        return self(x).sigmoid()[0].cpu().numpy()

    @classmethod
    def load(cls, directory):
        net = cls()
        net.load_state_dict(load_file(Path(directory) / "world.safetensors"))
        return net.eval().requires_grad_(False)
