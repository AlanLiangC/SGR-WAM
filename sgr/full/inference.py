"""Batch the published OneFlow transition without sharing episode state."""

from dataclasses import dataclass

import numpy as np
import torch
from nomoswam.semantic.rt_wam import DTYPE, prefill
from oneflow_policy.core.state import collect_finite_checks

from ..e2e.policy import noise
from ..feedback.language import pooled
from ..streams.policy import advance


@dataclass
class Stream:
    text: torch.Tensor
    tick: int = 0
    previous: tuple | None = None


class Graph:
    """Capture once per batch shape. Outputs must be copied before the next replay."""

    def __init__(self, call, inputs):
        self.buffers = [x.clone() for x in inputs]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                call(*self.buffers)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = call(*self.buffers)
        torch.cuda.current_stream().wait_stream(stream)

    def run(self, inputs):
        for buf, src in zip(self.buffers, inputs, strict=True):
            buf.copy_(src)
        self.graph.replay()
        return self.output


class Engine:
    def __init__(self, policy, batch=4, graphs=True):
        self.policy = policy
        self.model = policy.model
        self.device = policy.device
        self.batch = batch
        self.graphs = {} if graphs else None
        self.noises = {}

    def reset(self, instruction):
        return Stream(self.policy.language(instruction).to(self.device, DTYPE))

    def compute(self, images, q, normalized, text, fresh, *previous):
        core = self.model.core
        x = images.permute(0, 3, 1, 2).to(DTYPE) * (2 / 255) - 1
        z = core.vae.model.encode(x.unsqueeze(2), core.vae.scale)[:, :, 0].contiguous()
        if previous:
            nodes, past, past_q, past_u = previous
        else:
            nodes, past, past_q, past_u = None, z, q, q[:, None].expand(-1, 8, -1)
        inputs = dict(
            video=z[:, :, None],
            q=q,
            text=text,
            language=pooled(text).to(DTYPE),
            has_past=torch.full(
                (len(q),), bool(previous), device=q.device, dtype=torch.bool
            ),
            past=past,
            past_q=past_q,
            past_u=past_u,
        )
        cache = prefill(core, inputs["video"], normalized, text)
        semantic = self.model.semantic_context(inputs, normalized)
        with collect_finite_checks() as checks:
            updated = advance(self.model, cache, semantic["residual"], nodes, fresh, q)
        valid = torch.stack(checks).all() if checks else torch.isfinite(updated).all()
        return updated.float(), z, semantic["fail"].sigmoid(), valid

    @torch.inference_mode()
    def predict(self, items):
        """A cold start runs 10 serial stages. A warm stream advances all 10 at once."""
        n = len(items)
        if not 1 <= n <= self.batch:
            raise ValueError("Invalid batch")
        cold = items[0][0].previous is None
        if any(
            (s.previous is None) != cold or (s.tick == 0) != cold for s, _, _ in items
        ):
            raise ValueError("Cannot mix cold and warm trajectories")
        if len({id(s) for s, _, _ in items}) != n:
            raise ValueError("A lane can have only one outstanding observation")
        size = self.batch if n > 1 else 1
        padded = [*items, *([items[0]] * (size - n))]
        states, frames, positions = zip(*padded)
        q = np.stack(positions)
        if q.shape != (size, 14) or not np.isfinite(q).all():
            raise ValueError("Invalid proprioception")
        for s in states:
            if s.tick not in self.noises:
                self.noises[s.tick] = noise(self.device, s.tick, 32)[0]
        tensors = [
            torch.from_numpy(np.stack(frames)).to(self.device),
            torch.as_tensor(q, dtype=torch.float32, device=self.device),
            torch.as_tensor(
                self.model.codec.normalize(q), device=self.device, dtype=DTYPE
            ),
            torch.stack([s.text for s in states]),
            torch.stack([self.noises[s.tick] for s in states]),
        ]
        if not cold:
            tensors.extend(
                torch.stack(v) for v in zip(*(s.previous for s in states), strict=True)
            )
        if self.graphs is not None:
            key = (size, cold)
            if key not in self.graphs:
                self.graphs[key] = Graph(self.compute, tensors)
            updated, z, risk, valid = self.graphs[key].run(tensors)
        else:
            updated, z, risk, valid = self.compute(*tensors)
        pred = self.model.solver.endpoint(updated[:n])
        controls = np.ascontiguousarray(
            self.model.codec.decode(pred.cpu().numpy()), np.float32
        )
        risks = risk[:n].float().cpu().numpy()
        if (
            not bool(valid)
            or controls.shape != (n, 8, 14)
            or not np.isfinite(controls).all()
            or not np.isfinite(risks).all()
        ):
            raise FloatingPointError("Non-finite OneFlow output")
        actual = torch.from_numpy(controls).to(self.device)
        for i, (s, _, _) in enumerate(items):
            s.previous = updated[i].clone(), z[i].clone(), tensors[1][i], actual[i]
            s.tick += 8
        return controls, risks
