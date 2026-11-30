"""Load tensors from packed byte blobs."""

from __future__ import annotations

import math
import os
from threading import Lock

import torch

from rwkv_ssd.runtime.manifest import TensorEntry

_DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "int64": torch.int64,
    "int32": torch.int32,
}

# Precomputed element sizes for each supported dtype (avoids creating a
# 0-element tensor on every ``tensor_from_bytes`` call just to read
# ``element_size()`` — that was a hot-path allocation).
_PINNED_H2D_LOCK = Lock()
_PENDING_PINNED_SLABS: list[tuple[torch.cuda.Event, torch.Tensor]] = []
_DTYPE_ELEM_SIZE: dict[torch.dtype, int] = {
    dt: torch.empty(0, dtype=dt).element_size() for dt in _DTYPE_MAP.values()
}


def dtype_from_entry(entry: TensorEntry) -> torch.dtype:
    dt = _DTYPE_MAP.get(entry.dtype)
    if dt is None:
        raise ValueError(f"unsupported tensor dtype in manifest: {entry.dtype}")
    return dt


def _upload_cuda_slab(source: bytes | bytearray | memoryview, device: torch.device) -> torch.Tensor:
    pinned = os.environ.get("RWKV_CUDA_PINNED_SLAB", "0").strip().lower()
    if device.type != "cuda" or pinned not in ("1", "true", "on", "yes"):
        return torch.frombuffer(source, dtype=torch.uint8).to(device=device)

    host = torch.frombuffer(source, dtype=torch.uint8).pin_memory()
    stream = torch.cuda.current_stream(device)
    slab = host.to(device=device, non_blocking=True)
    event = torch.cuda.Event(blocking=False)
    event.record(stream)
    with _PINNED_H2D_LOCK:
        remaining = []
        for pending_event, pending_host in _PENDING_PINNED_SLABS:
            if not pending_event.query():
                remaining.append((pending_event, pending_host))
        remaining.append((event, host))
        while len(remaining) > 8:
            old_event, _ = remaining.pop(0)
            old_event.synchronize()
        _PENDING_PINNED_SLABS[:] = remaining
    return slab


def raw_layer_to_device(
    data: bytes | bytearray | memoryview,
    base: int,
    entries: list[TensorEntry],
    device: torch.device,
) -> dict[str, torch.Tensor] | None:
    """Upload a validated dense span once and view its disjoint tensor ranges."""
    if device.type not in ("xpu", "cuda") or len(entries) < 2:
        return None
    layout = []
    for entry in entries:
        dtype = dtype_from_entry(entry)
        itemsize = _DTYPE_ELEM_SIZE[dtype]
        start = entry.offset - base
        stop = start + entry.length
        if (
            start < 0 or stop > len(data) or start % itemsize
            or entry.length <= 0 or entry.length != math.prod(entry.shape) * itemsize
        ):
            return None
        layout.append((start, stop, entry, dtype))
    ranges = sorted((start, stop) for start, stop, _, _ in layout)
    if any(start < prev_end for (_, prev_end), (start, _) in zip(ranges, ranges[1:])):
        return None
    # Never transfer a large skipped weight simply because two requested
    # entries happen to straddle it. Ordinary alignment padding is small.
    if len(data) - sum(entry.length for entry in entries) > 4096 * len(entries):
        return None
    view = memoryview(data)
    source = bytearray(view) if view.readonly else view
    slab = _upload_cuda_slab(source, device)
    return {
        entry.name: slab[start:stop].view(dtype).reshape(entry.shape)
        for start, stop, entry, dtype in layout
    }


def tensor_from_bytes(
    data: bytes | bytearray | memoryview, entry: TensorEntry, device: torch.device,
    *, borrow_writable: bool = False,
) -> torch.Tensor:
    dt = dtype_from_entry(entry)
    elem_size = _DTYPE_ELEM_SIZE[dt]
    expected = entry.numel * elem_size
    if len(data) != expected:
        raise ValueError(
            f"byte length mismatch for {entry.name}: got {len(data)}, expected {expected}"
        )
    # Avoid exposing a read-only buffer to Torch. CPU callers normally
    # need independent storage; a transient layer with an owned slab can
    # keep a view instead. Torch holds the Python buffer until the view dies.
    if isinstance(data, bytearray):
        buf: bytearray | memoryview = data
        owns_buffer = False
    elif isinstance(data, memoryview) and not data.readonly:
        buf = data
        owns_buffer = False
    else:
        buf = bytearray(data)
        owns_buffer = True
    t = torch.frombuffer(buf, dtype=dt).reshape(entry.shape)
    if device.type == "cpu":
        # The bytearray made from immutable input is already private. Only
        # clone when the caller could still write to the borrowed storage.
        return t if owns_buffer or borrow_writable else t.clone()
    # Blocking transfer: the source buffer stays alive until the copy finishes.
    return t.to(device=device)
