"""Frozen Wan 2.2 image encoder compatible with the local three-camera cache."""

import importlib.util
import os
from pathlib import Path
import numpy as np
import torch
from PIL import Image


def compose(views):
    def resize(frame, w, h):
        return np.asarray(
            Image.fromarray(frame).resize((w, h), Image.Resampling.BILINEAR)
        )

    return np.concatenate(
        (
            resize(views[0], 320, 256),
            np.concatenate([resize(view, 160, 128) for view in views[1:]], axis=1),
        ),
        axis=0,
    )


def weights():
    return Path(
        os.environ.get(
            "SGR_WAN_VAE",
            Path(__file__).resolve().parents[4]
            / "pure_checkpoints/Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth",
        )
    )


def load_encoder(device):
    path = Path(
        os.environ.get(
            "SGR_WAN_SOURCE",
            Path(__file__).resolve().parents[3]
            / "NomosWAM/third_party/FastWAM/src/fastwam/models/wan22/wan_video_vae.py",
        )
    )
    spec = importlib.util.spec_from_file_location("wan_image_vae", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    state = torch.load(weights(), map_location="cpu", weights_only=True, mmap=True)
    # Preserve the original normalization buffers and discard the unused video decoder.
    with torch.device("meta"):
        model = module.VideoVAE38_(z_dim=48, dim=160)
    model.load_state_dict(state, strict=True, assign=True)
    del model.decoder, model.conv2
    # clear_cache() counts decoder convolutions when resetting temporal state.
    model.decoder = torch.nn.Identity()
    original = module.VideoVAE38_
    try:
        module.VideoVAE38_ = lambda **kw: model
        encoder = module.WanVideoVAE38()
    finally:
        module.VideoVAE38_ = original
    return encoder.requires_grad_(False).eval().to(device=device, dtype=torch.bfloat16)


@torch.no_grad()
def encode(encoder, rgb):
    x = torch.as_tensor(
        np.stack([compose(scene) for scene in rgb]), device=encoder.mean.device
    )
    x = (
        x.to(torch.bfloat16).permute(0, 3, 1, 2)[:, :, None].contiguous() * (2 / 255)
        - 1
    )
    return encoder.model.encode(x, encoder.scale)[:, :, 0].contiguous()


def compact(z):
    return z.clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)


def unpack(z):
    return z.view(torch.float8_e4m3fn).to(torch.bfloat16)
