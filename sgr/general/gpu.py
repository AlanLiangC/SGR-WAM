"""Read NVML in-process. Count only this worker's live tensors toward its floor."""

import ctypes
from dataclasses import dataclass

import torch
import torch.distributed as dist


MIB = 1 << 20
GIB = 1 << 30


def _check(code):
    if code:
        raise RuntimeError(f"NVML error {code}. Check driver and device visibility")


class _MemoryInfo(ctypes.Structure):
    # v2 distinguishes driver reservations from live memory, as nvidia-smi does.
    _fields_ = [
        ("version", ctypes.c_uint32),
        ("total", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64),
        ("free", ctypes.c_uint64),
        ("used", ctypes.c_uint64),
    ]


class Memory:
    def __init__(self, device):
        self.device = device
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        _check(self.lib.nvmlInit_v2())
        props = torch.cuda.get_device_properties(device)
        self.uuid = "GPU-" + str(props.uuid).removeprefix("GPU-")
        self.handle = ctypes.c_void_p()
        _check(
            self.lib.nvmlDeviceGetHandleByUUID(
                self.uuid.encode(), ctypes.byref(self.handle)
            )
        )
        index = ctypes.c_uint()
        _check(self.lib.nvmlDeviceGetIndex(self.handle, ctypes.byref(index)))
        self.index = index.value
        self.total, _ = self.read()

    def read(self):
        fields = _MemoryInfo()
        fields.version = ctypes.sizeof(_MemoryInfo) | (2 << 24)
        _check(self.lib.nvmlDeviceGetMemoryInfo_v2(self.handle, ctypes.byref(fields)))
        return fields.total, fields.used

    def capacity(self):
        free = torch.cuda.mem_get_info(self.device)[0]
        limits = torch.tensor(
            [-self.total, free], dtype=torch.int64, device=self.device
        )
        dist.all_reduce(limits, op=dist.ReduceOp.MIN)
        negative_total, free = limits.tolist()
        return -negative_total, free

    def report(self, floor):
        total, used = self.read()
        row = torch.tensor(
            [
                self.index,
                total,
                used,
                torch.cuda.memory_allocated(self.device),
                torch.cuda.max_memory_allocated(self.device),
            ],
            dtype=torch.long,
            device=self.device,
        )
        rows = row.new_empty((dist.get_world_size(), row.numel()))
        dist.all_gather_into_tensor(rows, row)
        return check_memory(rows.tolist(), floor)


def check_memory(rows, floor):
    result = []
    for index, total, used, live, peak in rows:
        if min(live, used) * 100 < floor * total:
            raise RuntimeError(
                f"GPU {index} below {floor}%: {live / MIB:.0f} MiB in live tensors, "
                f"{used / MIB:.0f} MiB used, {total / MIB:.0f} MiB total. "
                "Use a denser training index (--stride 1) or add training tasks."
            )
        result.append(
            dict(
                gpu=index,
                total_mib=round(total / MIB),
                used_mib=round(used / MIB),
                used_pct=round(used * 100 / total, 2),
                live_mib=round(live / MIB),
                live_pct=round(live * 100 / total, 2),
                peak_live_mib=round(peak / MIB),
            )
        )
    return result


@dataclass(frozen=True)
class Layout:
    partitions: int
    replicas: int
    dtype: torch.dtype
    spans: int = 1


def layout(windows, shape, world, total, free, floor, precision):
    """Prefer a compact cache that fits on every GPU, including the smallest."""
    sizes = {"bf16": torch.bfloat16, "fp32": torch.float32}
    choices = sizes.values() if precision == "auto" else [sizes[precision]]
    # Leave space for graph workspaces, gradients and activations.
    budget = free - max(5 * GIB, int(0.13 * total))
    # Try disjoint shards first. If e.g. a full copy needs 40 GiB while a half
    # copy needs only 20 GiB, each worker can sample 3 of 4 adjacent intervals.
    for spans in range(1, world + 1):
        for partitions in range(spans, world + 1):
            if world % partitions:
                continue
            for dtype in choices:
                size = (
                    (windows * spans // partitions)
                    * shape[0]
                    * shape[1]
                    * dtype.itemsize
                )
                if floor * total <= 100 * size and size <= budget:
                    return Layout(partitions, world // partitions, dtype, spans)
    raise ValueError(
        f"No useful feature layout for {windows} train windows on {world} GPU(s) "
        f"at {floor}% minimum ({total / MIB:.0f} MiB total, {free / MIB:.0f} MiB free). "
        "Use --stride 1, more tasks, a different task subset, or change the number of GPUs. "
        "No training started."
    )
