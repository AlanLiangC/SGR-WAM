"""Read NVML in-process. Count only this worker's live tensors toward its floor."""

import ctypes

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
            {
                "gpu": index,
                "total_mib": round(total / MIB),
                "used_mib": round(used / MIB),
                "used_pct": round(used * 100 / total, 2),
                "live_mib": round(live / MIB),
                "live_pct": round(live * 100 / total, 2),
                "peak_live_mib": round(peak / MIB),
            }
        )
    return result
