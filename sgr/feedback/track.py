"""Trajectory-level checkpoint selection on complete, disjoint native calibration starts."""

import json

import torch
import torch.distributed as dist
from nomoswam.semantic.rt_wam import prefill, velocity
from safetensors.torch import load_file

from ..large.vision import unpack
from . import stair
from .foundation import Text
from .rolling import condition, denoise


def read(path):
    return json.loads(path.read_text())


class Tracks:
    def __init__(self, root, data, device, codec):
        source = load_file(data)
        info = read(data.with_suffix(".json"))
        group = {
            k.split("/")[-1]: v
            for k, v in source.items()
            if k.startswith("val/tracks/")
        }
        starts = torch.where(group["offset"] == 0)[0].tolist()
        final = [v - 1 for v in starts[1:]] + [len(group["offset"]) - 1]
        episodes = list(zip(starts, final, strict=True))[
            dist.get_rank() :: dist.get_world_size()
        ]
        if not episodes:
            raise ValueError("No native calibration scenes")
        encoder = Text()
        prompts = []
        for i, end in episodes:
            name = info["tasks"][int(group["task"][i])]
            start = int(group["start"][i])
            if (start - 1200000) // 100 % 8 != 4:
                raise ValueError("Calibration split mismatch")
            if not torch.equal(group["offset"][i : end + 1], torch.arange(end + 1 - i)):
                raise ValueError("Incomplete calibration trajectory")
            scene = read(root / "scenes/train" / name / str(start) / "scene.json")
            prompts.append(encoder(scene["instruction"]))
        self.text = torch.stack(prompts).to(device, torch.bfloat16)
        self.starts, self.ends = torch.tensor(episodes, device=device).T
        self.n = max(end - i + 1 for i, end in episodes)
        self.z = unpack(source["latents"][group["z"]].to(device))
        self.q = group["q"].to(device)
        self.state = torch.from_numpy(codec.normalize(group["q"])).to(
            device, torch.bfloat16
        )
        self.u = group["u"][:, :8].to(device)
        self.valid = torch.arange(8, device=device)[None, :] < group["valid"][
            :, None
        ].to(device)
        self.codec = codec

    @torch.inference_mode()
    def measure(self, net, align, teacher, *, release=False):
        align.eval()
        d = self.text.device
        batch = len(self.starts)
        ts, dt = net.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=10, device=d, dtype=torch.bfloat16
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            language = align.goals.instruction(self.text)
        running = torch.zeros(6, device=d, dtype=torch.float64)
        running[5] = batch
        x = None
        jaw = torch.arange(14, device=d) % 7 == 6
        for i in range(self.n):
            valid = self.starts + i <= self.ends
            idx = torch.minimum(self.starts + i, self.ends)
            state, z, q = self.state[idx], self.z[idx], self.q[idx]
            gen = torch.Generator().manual_seed(i * 8)
            if release:
                if i % 3 == 0:
                    cache = prefill(net, z[:, :, None], state, self.text)
                    x = (
                        torch.randn(1, 32, 14, generator=gen)
                        .expand(batch, -1, -1)
                        .to(d, torch.bfloat16)
                    )
                    for j in range(len(ts)):
                        x = (
                            x
                            + velocity(net, cache, x, ts[j : j + 1].expand(batch))
                            * dt[j]
                        )
                else:
                    x = x[:, 8:]
            else:
                cache = condition(net, align, teacher, z, q, state, self.text, language)
                noise = (
                    torch.randn(1, 8 if i else 32, 14, generator=gen)
                    .expand(batch, -1, -1)
                    .to(d)
                )
                x = denoise(
                    net, cache, stair.shift(x, noise), align.cfg["steps"], i == 0
                )
            error = (align.absolute(x[:, :8]) - self.u[idx]).abs()
            live = self.valid[idx] & valid[:, None]
            delta = error * live[:, :, None]
            running[0] += (delta / teacher.scale).mean(2).sum()
            running[1] += (delta * ~jaw).sum() / 12
            running[2] += (delta * jaw).sum() / 2
            running[3] += live.sum()
            running[4] += valid.sum()
        dist.all_reduce(running)
        if not torch.isfinite(running).all():
            raise ValueError("Non-finite tracking errors")
        norm, joint, grip, n, views, episodes = running.tolist()
        return {
            "score": norm / n,
            "joint_mae": joint / n,
            "grip_mae": grip / n,
            "windows": int(views),
            "commands": int(n),
            "scenes": int(episodes),
        }
