"""Fast CPU Trinity LUT2 layer decode (tok/s path — minimize gather + cast cost)."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np
import torch

from rwkv_ssd.runtime.lut_gather_kernel import (
    _numba_available,
    gather_lut2_layer,
    resolve_lut_kernel,
)
from rwkv_ssd.runtime.tensor_loader import dtype_from_entry
from rwkv_ssd.runtime.trinity_codec import (
    _lut2_inner_view,
    decode_trinity_lut2_to_tensor,
    is_flute_lut2_blob,
    is_hadamard_lut2_blob,
    is_grouped_lut2_blob,
)

if TYPE_CHECKING:
    from rwkv_ssd.runtime.manifest import TensorEntry


def _use_bf16_direct_gather(dt: torch.dtype) -> bool:
    if dt != torch.bfloat16:
        return False
    if os.environ.get("RWKV_LUT_BF16_NATIVE", "auto").strip().lower() in (
        "0",
        "false",
        "off",
        "no",
    ):
        return False
    kernel = resolve_lut_kernel()
    # ``resolve_lut_kernel`` resolves ``auto`` to one of the concrete
    # backends, so the check is just ``native`` (preferred) or ``numba``
    # (when available). The native path writes bf16 bits directly; the
    # numba path uses the ``gather_packed_bf16`` kernel.
    if kernel == "native":
        return True
    return kernel == "numba" and _numba_available()


def decode_lut2_layer_cpu_fast(
    raw: bytes | memoryview,
    entries: list[TensorEntry],
    base: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """
    Layer-batched LUT2 → bf16 on CPU.

    One fused gather (native bf16 or numba when available), optional dtype conversion,
    then views into the slab (no per-tensor clone — ``prepare_layer_for_z``
    owns layout copies).
    """
    out: dict[str, torch.Tensor] = {}
    batches: dict[torch.dtype, list[tuple[memoryview, TensorEntry]]] = {}
    cpu = torch.device("cpu")
    raw_view = memoryview(raw)
    for entry in sorted(entries, key=lambda e: e.offset):
        start = entry.offset - base
        blob = raw_view[start : start + entry.length]
        if is_grouped_lut2_blob(blob) or is_hadamard_lut2_blob(blob) or is_flute_lut2_blob(blob):
            out[entry.name] = decode_trinity_lut2_to_tensor(blob, entry, device, decode_device=cpu)
        else:
            batches.setdefault(dtype_from_entry(entry), []).append((blob, entry))
    for dt, batch in batches.items():
        out.update(_decode_plain_lut2_batch(batch, dt, device))
    return out


def _decode_plain_lut2_batch(
    batch: list[tuple[memoryview, TensorEntry]], dt: torch.dtype, device: torch.device,
) -> dict[str, torch.Tensor]:
    total = sum(e.numel for _, e in batch)
    native_bf16 = _use_bf16_direct_gather(dt)
    meta: list[tuple[str, tuple[int, ...], int, int]] = []
    slices: list[tuple[int, np.ndarray, np.ndarray, int]] = []
    off = 0
    for blob, entry in batch:
        codebook, idx_view, _row_stride = _lut2_inner_view(blob, entry)
        packed = np.frombuffer(idx_view, dtype=np.uint8)
        n = entry.numel
        if packed.size < (n + 3) // 4:
            raise ValueError(f"trinity_lut2 indices short for {entry.name}")
        slices.append((off, codebook, packed, n))
        meta.append((entry.name, tuple(entry.shape), off, n))
        off += n

    if native_bf16:
        flat_u16 = np.empty(total, dtype=np.uint16)
        gather_lut2_layer(flat_u16, slices, bf16_out=True)
        t_flat = torch.frombuffer(flat_u16, dtype=torch.bfloat16)
    else:
        flat = np.empty(total, dtype=np.float32)
        gather_lut2_layer(flat, slices)
        t_flat = torch.from_numpy(flat)
        if dt != torch.float32:
            t_flat = t_flat.to(dtype=dt)
    if device.type != "cpu":
        t_flat = t_flat.to(device=device)
    out: dict[str, torch.Tensor] = {}
    for name, shape, start, numel in meta:
        out[name] = t_flat[start : start + numel].reshape(shape)
    return out
