"""Graphable WAM forward/backward with one FP32 gradient reduction per step."""

import time

import torch
import torch.distributed as dist
from torch.nn import functional as F


def cached_loss(net, cache, batch, weight):
    demos = cache.samplers[0].draw(batch)
    tokens, q, text, action, _ = cache.get(demos)
    state = net.encode_tokens(tokens, q, text, cached=True)
    flow = net.flow_loss(state, q, action)
    event = flow.new_zeros(())
    if len(cache.samplers) == 2:
        measured = cache.samplers[1].draw(batch)
        tokens, q, text, action, y = cache.get(measured)
        state = net.encode_tokens(tokens, q, text, policy=False, cached=True)
        # Cache construction checks all measured labels once, outside the graph.
        logits = net.logits(state, q, action[:, None])[:, 0]
        event = F.binary_cross_entropy_with_logits(logits, y)
    return flow + weight * event, torch.stack((flow.detach(), event.detach()))


def bind_gradients(net, joint):
    """Preassign .grad views. Unused BC heads keep grad=None, including in AdamW."""
    params = [
        p
        for name, p in net.named_parameters()
        if p.requires_grad and (joint or not name.startswith(("command.", "effect.")))
    ]
    flat = params[0].new_zeros(sum(p.numel() for p in params))
    start = 0
    for p in params:
        p.grad = flat[start : start + p.numel()].view_as(p)
        start += p.numel()
    return flat


class Step:
    def __init__(self, net, cache, batch, weight, *, graphs):
        self.net, self.cache, self.batch, self.weight = net, cache, batch, weight
        self.grad = bind_gradients(net, len(cache.samplers) == 2)
        self.total = self.grad.new_zeros(2)
        self.graph = None
        # Warm up on the non-default stream. No parameter updates during warmup.
        for _ in range(3):
            self.backward()
        if graphs:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.backward()
        self.total.zero_()

    def backward(self):
        self.grad.zero_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            value, parts = cached_loss(self.net, self.cache, self.batch, self.weight)
        value.backward()
        if dist.get_world_size() > 1:
            dist.all_reduce(self.grad, op=dist.ReduceOp.AVG)
        norm = torch.linalg.vector_norm(self.grad)
        torch._assert_async(
            torch.isfinite(norm) & value.isfinite(), "Non-finite WAM loss or gradient"
        )
        self.grad.mul_((1.0 / (norm + 1e-6)).clamp(max=1.0))
        self.total.add_(parts)

    def __call__(self):
        if self.graph is None:
            self.backward()
        else:
            self.graph.replay()

    def losses(self, count):
        parts = self.total / count
        dist.all_reduce(parts, op=dist.ReduceOp.AVG)
        self.total.zero_()
        return parts.tolist()


def timed(step, count, monitor, floor):
    # Make initialization and first-graph launch costs independent of timing.
    for _ in range(5):
        step()
    step.total.zero_()
    dist.barrier()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(count):
        step()
    torch.cuda.synchronize()
    elapsed = step.grad.new_tensor(time.perf_counter() - start)
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    seconds = elapsed.item()
    flow, bce = step.losses(count)
    batch = step.batch * dist.get_world_size()
    streams = len(step.cache.samplers)
    return dict(
        batch_per_gpu=step.batch,
        global_batch_per_stream=batch,
        streams=streams,
        steps=count,
        step_ms=round(seconds * 1000 / count, 3),
        windows_per_second=round(count * batch * streams / seconds, 1),
        flow=flow,
        bce=bce if streams == 2 else None,
        vram=monitor.report(floor),
    )
