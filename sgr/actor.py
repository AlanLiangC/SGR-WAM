"""Two planar contacts from four endpoint heatmaps in a calibrated head view."""

import math

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

# Static ARX head calibration and region containing the two planar contacts.
TOP, BOTTOM, LEFT, RIGHT = 168, 312, 48, 592


def table():
    y, x = torch.meshgrid(
        torch.arange(TOP + 0.5, BOTTOM, 2), torch.arange(LEFT + 0.5, RIGHT, 2), indexing="ij"
    )
    f = 288.13254
    v = (239.5 - y) / f
    # Coin centre and bank slot planes. Projected grid has one point per output pixel.
    z = torch.tensor([0.781, 0.781, 0.8755, 0.8755])[:, None, None]
    d = (1.308 - z) / (math.sqrt(0.75) - v * 0.5)
    xy = torch.stack([(x - 319.5) * d / f, (0.5 + math.sqrt(0.75) * v) * d - 0.41], dim=-1)
    return xy.view(4, -1, 2)


class ContactActor(nn.Module):
    """The two endpoints specify the centre and heading of an action target."""

    def __init__(self):
        super().__init__()
        layers = []
        for i, (a, b) in enumerate(
            [(3, 24), (24, 32), (32, 32), (32, 48), (48, 48), (48, 64), (64, 64)]
        ):
            layers += [
                nn.Conv2d(a, b, 4 if not i else 3, 2 if not i else 1, 1, bias=False),
                nn.BatchNorm2d(b),
                nn.SiLU(),
            ]
        self.net = nn.Sequential(*layers, nn.Conv2d(64, 4, 1))
        self.register_buffer("coords", table(), persistent=False)

    def maps(self, image):
        img = image.permute(0, 3, 1, 2).float() / 127.5 - 1.0
        return self.net(img).flatten(2).float()

    def loss(self, image, targets):
        angles = targets[:, :, 2]
        axis = torch.stack((angles.cos(), angles.sin()), dim=-1)
        points = (
            targets[:, :, None, :2]
            + axis[:, :, None, :] * targets.new_tensor([-0.015, 0.015])[None, None, :, None]
        )
        error = self.coords - points.flatten(1, 2)[:, :, None, :]
        heatmaps = F.softmax(-0.5 * (error / 0.0035).square().sum(-1), dim=-1)
        return -(heatmaps * F.log_softmax(self.maps(image), dim=-1)).sum(-1).mean()

    def forward(self, image):
        heat = F.softmax(self.maps(image), dim=-1)
        points = (self.coords * heat.unsqueeze(-1)).sum(2).reshape(-1, 2, 2, 2)
        axis = points[:, :, 1] - points[:, :, 0]
        yaw = torch.atan2(axis[..., 1], axis[..., 0])
        return torch.cat([points.mean(2), yaw.unsqueeze(-1)], -1)

    @classmethod
    def load(cls, directory):
        net = cls()
        net.load_state_dict(load_file(directory / "actor.safetensors"))
        return net.eval().requires_grad_(False)


class ContactEncoder(nn.Module):
    """Pack contact poses into the format of the shared primitive decoder."""

    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, rgb):
        crop = rgb[:, TOP:BOTTOM, LEFT:RIGHT]
        contacts = self.actor(crop).flatten(1)
        valid = crop.any(dim=(1, 2, 3)).to(contacts.dtype).unsqueeze(1)
        return torch.cat((contacts, valid), 1)
