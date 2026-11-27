"""
Compression Trinity pack codec (thesis Ch.6 — engine path, CPU v1).

Stages on disk (mutually exclusive with M5 scale_u8/u4 per deployment):

1. **trinity_lut2** — 4-entry per-tensor LUT, 2 bits/weight (~8× vs dense FP16).
   Default codebook: K-means (Lloyd's algorithm) on the flat weight tensor.
   Use ``trinity_lut2_linspace`` for the legacy equally-spaced codebook (back-compat
   for existing packs). Use ``trinity_lut2_hadamard_kmeans`` for the
   QuIP#-style Hadamard-rotated K-means (best 2-bit quality on LLM weights).
2. **trinity** — LUT payload + zlib entropy (ANS stand-in until nvCOMP is wired).

2:4 structured sparsity is **not** in the blob yet; thesis treats it as compute-side
(Tensor Core), not extra storage at 2-bit granularity.

Measured SNR on rwkv7-g1d-0.1b ``blocks.0.att.receptance.weight`` (768×768 bf16):

  +------------------------------+--------+
  | codebook                     | SNR    |
  +------------------------------+--------+
  | linspace (legacy)            | -13.8dB|
  | kmeans (default, this build) |  +7.8dB|
  | hadamard_kmeans (best)       |  +9.0dB|
  +------------------------------+--------+
"""

from __future__ import annotations

import os
import struct
import threading
import zlib
from typing import Literal

import numpy as np
import torch

from rwkv_ssd.runtime.manifest import TensorEntry
from rwkv_ssd.runtime.tensor_loader import dtype_from_entry
from rwkv_ssd.runtime.trinity_codebook import (
    codebook_linspace as _codebook_linspace,
    codebook_kmeans as _codebook_kmeans,
    codebooks_groupwise_kmeans as _codebooks_groupwise_kmeans,
    codebooks_groupwise_symmetric as _codebooks_groupwise_symmetric,
    random_hadamard_matrix as _random_hadamard_matrix,
    apply_rotation as _apply_rotation,
    invert_rotation as _invert_rotation,
    hadamard_transform as _hadamard_transform,
    invert_hadamard_transform as _invert_hadamard_transform,
)

_LUT2_MAGIC = b"TR2\x01"
_LUT2_MAGIC_FLUTE = b"TR2\x02"
_LUT2_MAGIC_GROUPED = b"TR2\x03"
_LUT2_MAGIC_GROUPED_FP16 = b"TR2\x04"
_LUT2_MAGIC_GROUPED_RESIDUAL = b"TR2\x05"
_LUT2_MAGIC_INPUT_FP16 = b"TR2\x06"
_LUT2_MAGIC_INPUT_RESIDUAL = b"TR2\x07"
_LUT2_MAGIC_HADAMARD = b"TR2\x08"
LUT2_MAGIC = _LUT2_MAGIC  # public alias
ANS_MAGIC = b"TRA\x01"
TCL_MAGIC = b"TCL\x01"  # one zlib blob per layer (concat LUT2 payloads)
TCL_RAW_MAGIC = b"TCL\x02"  # concat LUT2 payloads, no zlib (throughput path)
CODEBOOK_FLOATS = 4
CODEBOOK_BYTES = CODEBOOK_FLOATS * 4
LUT2_HEADER_BYTES = len(LUT2_MAGIC) + CODEBOOK_BYTES


CodebookAlgo = Literal[
    "linspace",
    "kmeans",
    "groupwise_kmeans",
    "groupwise_kmeans_fp16",
    "groupwise_kmeans_residual",
    "groupwise_kmeans_salient",
    "groupwise_symmetric_fp16",
    "groupwise_input_fp16",
    "groupwise_input_residual",
    "groupwise_kmeans_activation",
    "groupwise_residual_activation",
    "hadamard_kmeans",
]


def is_grouped_lut2_blob(data: bytes | memoryview) -> bool:
    return len(data) >= 4 and bytes(data[:4]) in {
        _LUT2_MAGIC_GROUPED,
        _LUT2_MAGIC_GROUPED_FP16,
        _LUT2_MAGIC_GROUPED_RESIDUAL,
        _LUT2_MAGIC_INPUT_FP16,
        _LUT2_MAGIC_INPUT_RESIDUAL,
    }


def is_hadamard_lut2_blob(data: bytes | memoryview) -> bool:
    return len(data) >= 4 and bytes(data[:4]) == _LUT2_MAGIC_HADAMARD


def is_flute_lut2_blob(data: bytes | memoryview) -> bool:
    return len(data) >= 4 and bytes(data[:4]) == _LUT2_MAGIC_FLUTE


def _indices_groupwise(
    flat: np.ndarray, codebooks: np.ndarray, group_size: int
) -> np.ndarray:
    """Assign local codebook indices in bounded vectorized batches."""
    indices = np.empty(flat.size, dtype=np.uint8)
    groups = codebooks.shape[0]
    batch_groups = max(1, 1_000_000 // group_size)
    for first in range(0, groups, batch_groups):
        count = min(batch_groups, groups - first)
        start = first * group_size
        available = min(count * group_size, flat.size - start)
        values = flat[start : start + available]
        group_ids = np.arange(available, dtype=np.intp) // group_size
        local = codebooks[first : first + count]
        indices[start : start + available] = np.abs(
            values[:, None] - local[group_ids]
        ).argmin(axis=1).astype(np.uint8)
    return indices


def _refine_weighted_codebooks(
    flat: np.ndarray,
    codebooks: np.ndarray,
    weights: np.ndarray,
    group_size: int,
    *,
    iters: int = 8,
) -> np.ndarray:
    """Lloyd refinement minimizing activation-weighted squared error."""
    if weights.shape != flat.shape:
        raise ValueError("activation importance shape does not match weights")
    out = codebooks.astype(np.float32, copy=True)
    groups = out.shape[0]
    batch_groups = max(1, 750_000 // group_size)
    for first in range(0, groups, batch_groups):
        count = min(batch_groups, groups - first)
        start = first * group_size
        available = min(count * group_size, flat.size - start)
        values = np.zeros((count, group_size), dtype=np.float32)
        importance = np.zeros((count, group_size), dtype=np.float32)
        values.reshape(-1)[:available] = flat[start : start + available]
        importance.reshape(-1)[:available] = weights[start : start + available]
        centers = out[first : first + count]
        for _ in range(max(1, int(iters))):
            labels = np.abs(values[:, :, None] - centers[:, None, :]).argmin(axis=2)
            updated = centers.copy()
            for index in range(CODEBOOK_FLOATS):
                selected = labels == index
                weighted = np.where(selected, importance, 0.0)
                denominator = weighted.sum(axis=1, dtype=np.float64)
                numerator = (weighted * values).sum(axis=1, dtype=np.float64)
                present = denominator > 1e-12
                updated[present, index] = (
                    numerator[present] / denominator[present]
                ).astype(np.float32)
            updated.sort(axis=1)
            if np.max(np.abs(updated - centers)) < 1e-7:
                centers = updated
                break
            centers = updated
        out[first : first + count] = centers
    return out


def _residual_metadata(
    flat: np.ndarray,
    codebooks_fp16: np.ndarray,
    indices: np.ndarray,
    group_size: int,
    *,
    salient: bool = False,
    saliency_weights: np.ndarray | None = None,
) -> bytes:
    """Two exact-ish sparse residuals per group in a fixed 16-byte record."""
    groups = codebooks_fp16.shape[0]
    records = np.zeros(
        groups,
        dtype=np.dtype(
            [
                ("codebook", "<f2", (4,)),
                ("positions", "u1", (2,)),
                ("deltas", "<f2", (2,)),
                ("reserved", "u1", (2,)),
            ]
        ),
    )
    records["codebook"] = codebooks_fp16
    codebooks = codebooks_fp16.astype(np.float32)
    batch_groups = max(1, 1_000_000 // group_size)
    for first in range(0, groups, batch_groups):
        count = min(batch_groups, groups - first)
        start = first * group_size
        available = min(count * group_size, flat.size - start)
        values = flat[start : start + available]
        group_ids = np.arange(available, dtype=np.intp) // group_size
        reconstructed = codebooks[first : first + count][group_ids, indices[start : start + available]]
        residual = values - reconstructed
        padded = np.zeros((count, group_size), dtype=np.float32)
        padded.reshape(-1)[:available] = residual
        score = np.abs(padded)
        if saliency_weights is not None:
            weighted_score = np.zeros((count, group_size), dtype=np.float32)
            weighted_score.reshape(-1)[:available] = saliency_weights[
                start : start + available
            ]
            score *= weighted_score
        if salient:
            weights = np.zeros((count, group_size), dtype=np.float32)
            weights.reshape(-1)[:available] = np.abs(values)
            score *= weights
        if group_size == 1:
            positions = np.zeros((count, 2), dtype=np.uint8)
        else:
            positions = np.argpartition(score, -2, axis=1)[:, -2:].astype(
                np.uint8
            )
        selected = np.take_along_axis(padded, positions.astype(np.intp), axis=1)
        records["positions"][first : first + count] = positions
        records["deltas"][first : first + count] = selected.astype(np.float16)
    return records.tobytes()


def _build_codebook(
    flat: np.ndarray,
    *,
    algo: str,
    hadamard_seed: int = 42,
) -> np.ndarray:
    if algo == "linspace":
        return _codebook_linspace(flat)
    if algo == "kmeans":
        return _codebook_kmeans(flat)
    raise ValueError(f"unsupported codebook algo: {algo!r}")


def _indices_lut2(flat: torch.Tensor, codebook: np.ndarray) -> np.ndarray:
    cb = torch.from_numpy(codebook)
    ids = np.empty(flat.numel(), dtype=np.uint8)
    for start in range(0, flat.numel(), 1 << 20):
        stop = min(start + (1 << 20), flat.numel())
        diff = (flat[start:stop].unsqueeze(-1) - cb).abs_()
        ids[start:stop] = diff.argmin(dim=-1).to(torch.uint8).numpy()
    return ids


def _pack_2bit(indices: np.ndarray) -> bytes:
    idx = indices.astype(np.uint8).ravel()
    pad = (4 - idx.size % 4) % 4
    if pad:
        idx = np.append(idx, np.zeros(pad, dtype=np.uint8))
    out = np.empty(idx.size // 4, dtype=np.uint8)
    out[:] = (
        (idx[0::4] & 3)
        | ((idx[1::4] & 3) << 2)
        | ((idx[2::4] & 3) << 4)
        | ((idx[3::4] & 3) << 6)
    )
    return out.tobytes()


def _unpack_2bit_flute(
    data: bytes | memoryview,
    numel: int,
    shape: tuple[int, ...],
    row_stride: int,
) -> np.ndarray:
    if len(shape) != 2:
        raise ValueError("flute_row layout requires 2-D tensor")
    out_f, in_f = int(shape[0]), int(shape[1])
    packed = np.frombuffer(data, dtype=np.uint8)
    packed_cols = (in_f + 3) // 4
    if (numel != out_f * in_f or row_stride < packed_cols
            or packed.size < out_f * row_stride):
        raise ValueError("invalid flute_row payload size")
    rows = packed[:out_f * row_stride].reshape(out_f, row_stride)[:, :packed_cols]
    indices = np.empty((out_f, in_f), dtype=np.uint8)
    for lane in range(4):
        target = indices[:, lane::4]
        np.bitwise_and(rows[:, :target.shape[1]] >> (lane * 2), 3, out=target)
    return indices.ravel()


def _unpack_2bit(data: bytes | memoryview, numel: int) -> np.ndarray:
    packed = np.frombuffer(data, dtype=np.uint8)
    need = (numel + 3) // 4
    if packed.size < need:
        raise ValueError(f"trinity_lut2 indices short: {packed.size} vs {need}")
    packed = packed[:need]
    # Unpack four indices per byte in one strided vectorized pass.  The old
    # formulation built an intp position array and performed two indexed
    # gathers for every tensor; that overhead is noticeable for small 2-bit
    # matrices and is pure bookkeeping.  Keep the final byte separate so
    # tensors whose element count is not divisible by four remain unpadded in
    # the returned array.
    out = np.empty(numel, dtype=np.uint8)
    full = numel // 4
    if full:
        values = packed[:full]
        unpacked = out[: full * 4].reshape(full, 4)
        unpacked[:, 0] = values & 3
        unpacked[:, 1] = (values >> 2) & 3
        unpacked[:, 2] = (values >> 4) & 3
        unpacked[:, 3] = values >> 6
    remainder = numel - full * 4
    if remainder:
        value = int(packed[full])
        start = full * 4
        for index in range(remainder):
            out[start + index] = (value >> (index * 2)) & 3
    return out


def _lut2_inner_view(
    data: bytes | memoryview, entry: TensorEntry
) -> tuple[np.ndarray, memoryview, int | None]:
    """Return codebook, packed index view, optional row_stride (FLUTE layout)."""
    if len(data) < LUT2_HEADER_BYTES:
        raise ValueError(f"trinity_lut2 blob too short for {entry.name}")
    magic = bytes(data[:4])
    if magic not in (_LUT2_MAGIC, _LUT2_MAGIC_FLUTE):
        raise ValueError(f"bad trinity_lut2 magic for {entry.name}")
    codebook = np.frombuffer(
        data, dtype=np.float32, offset=4, count=CODEBOOK_FLOATS
    ).copy()
    idx_off = LUT2_HEADER_BYTES
    idx_view = memoryview(data)[idx_off:] if isinstance(data, bytes) else data[idx_off:]
    row_stride: int | None = None
    if magic == _LUT2_MAGIC_FLUTE:
        if len(entry.shape) != 2:
            raise ValueError(f"flute_row layout requires 2-D tensor for {entry.name}")
        in_f = int(entry.shape[1])
        packed_cols = (in_f + 3) // 4
        row_stride = ((packed_cols + 15) // 16) * 16
    return codebook, idx_view, row_stride


def _gather_lut2(
    codebook: np.ndarray,
    packed: np.ndarray,
    entry: TensorEntry,
) -> torch.Tensor:
    from rwkv_ssd.runtime.lut_gather_kernel import gather_lut2_packed

    n = entry.numel
    flat = np.empty(n, dtype=np.float32)
    gather_lut2_packed(flat, 0, codebook, packed, n)
    dt = dtype_from_entry(entry)
    return torch.from_numpy(flat).reshape(entry.shape).to(dtype=dt)


def _next_power_of_two(value: int) -> int:
    width = 1
    while width < value:
        width *= 2
    return width


def _decode_hadamard_lut2_cpu(
    data: bytes | memoryview, entry: TensorEntry
) -> torch.Tensor:
    """Decode the opt-in Hadamard+k-means format on CPU."""
    if len(entry.shape) != 2:
        raise ValueError(f"Hadamard LUT2 requires a 2-D tensor: {entry.name}")
    if len(data) < 28:  # magic + width + seed + four float32 centers
        raise ValueError(f"Hadamard LUT2 blob too short for {entry.name}")
    width, seed = struct.unpack("<II", data[4:12])
    input_width = int(entry.shape[1])
    expected_width = _next_power_of_two(input_width)
    if width != expected_width:
        raise ValueError(
            f"Hadamard width mismatch for {entry.name}: {width} vs {expected_width}"
        )
    rows = int(entry.shape[0])
    encoded_numel = rows * width
    codebook = np.frombuffer(
        data, dtype=np.float32, offset=12, count=CODEBOOK_FLOATS
    )
    packed = memoryview(data)[12 + CODEBOOK_BYTES :]
    indices = _unpack_2bit(packed, encoded_numel)
    rotated = codebook[indices].reshape(rows, width)
    restored = _invert_hadamard_transform(
        rotated, input_width, seed=seed, output_width=width
    )
    shaped = torch.from_numpy(restored.astype(np.float32, copy=False)).reshape(
        entry.shape
    )
    return shaped.to(dtype=dtype_from_entry(entry))


def _decode_grouped_lut2_cpu(
    codebooks: np.ndarray,
    packed: bytes | memoryview,
    entry: TensorEntry,
    group_size: int,
    *,
    residual_positions: np.ndarray | None = None,
    residual_deltas: np.ndarray | None = None,
) -> torch.Tensor:
    """Decode grouped LUT2 without a Python loop per codebook group.

    Grouped Trinity packs are the CPU default for quality-safe 2-bit weights.
    Their previous decoder iterated over every group and then iterated over
    every residual entry, which made decode time scale with Python dispatch
    rather than the actual gather.  The group dimension is regular on disk,
    so advanced indexing can gather all complete groups at once and only the
    final partial group needs a scalar slice.
    """
    numel = entry.numel
    if group_size <= 0:
        raise ValueError(f"invalid grouped trinity_lut2 size for {entry.name}")
    groups = (numel + group_size - 1) // group_size
    if codebooks.shape != (groups, CODEBOOK_FLOATS):
        raise ValueError(
            f"grouped trinity_lut2 codebook shape mismatch for {entry.name}: "
            f"{codebooks.shape} vs {(groups, CODEBOOK_FLOATS)}"
        )
    indices = _unpack_2bit(packed, numel)
    flat = np.empty(numel, dtype=np.float32)
    full_groups, remainder = divmod(numel, group_size)
    if full_groups:
        group_indices = indices[: full_groups * group_size].reshape(
            full_groups, group_size
        )
        group_ids = np.arange(full_groups, dtype=np.intp)[:, None]
        flat[: full_groups * group_size] = codebooks[:full_groups][
            group_ids, group_indices
        ].reshape(-1)
    if remainder:
        start = full_groups * group_size
        flat[start:] = codebooks[full_groups, indices[start:]]

    if residual_positions is not None and residual_deltas is not None:
        if residual_positions.shape != (groups, 2) or residual_deltas.shape != (
            groups,
            2,
        ):
            raise ValueError(f"grouped residual metadata shape mismatch for {entry.name}")
        # Positions in each fixed-size residual record are distinct by
        # construction.  Use direct indexed addition for complete groups and
        # mask the two slots in the final partial group.
        group_ids = np.arange(groups, dtype=np.intp)[:, None]
        absolute = group_ids * group_size + residual_positions.astype(np.intp)
        valid = absolute < numel
        flat[absolute[valid]] += residual_deltas[valid]

    shaped = torch.from_numpy(flat).reshape(entry.shape)
    return shaped.to(dtype=dtype_from_entry(entry))


def _default_codebook_algo() -> str:
    """Read codebook algo from env, default ``kmeans`` (new since v0.6.16)."""
    return os.environ.get("RWKV_TRINITY_CODEBOOK", "kmeans").strip().lower()


def encode_trinity_lut2(
    tensor: torch.Tensor,
    *,
    layout: str = "default",
    codebook: str | None = None,
    group_size: int = 256,
    importance: torch.Tensor | np.ndarray | None = None,
) -> bytes:
    flat = tensor.detach().float().cpu().flatten().numpy()
    algo = (codebook or _default_codebook_algo()).strip().lower()
    if algo == "hadamard_kmeans":
        if layout.strip().lower() not in ("default", ""):
            raise ValueError("hadamard_kmeans currently requires the default layout")
        if tensor.ndim != 2:
            raise ValueError("hadamard_kmeans requires a 2-D weight matrix")
        rows, input_width = (int(tensor.shape[0]), int(tensor.shape[1]))
        width = _next_power_of_two(input_width)
        seed = 42
        rotated = _hadamard_transform(
            flat.reshape(rows, input_width), seed=seed, output_width=width
        )
        rotated_flat = rotated.reshape(-1)
        codebook_values = _codebook_kmeans(rotated_flat, seed=seed)
        indices = _indices_lut2(torch.from_numpy(rotated_flat), codebook_values)
        # TR2\x08 stores the padded transform width and seed because the
        # inverse must be reproducible from the manifest shape alone.  The
        # payload is CPU-only by design; accelerator callers decode here and
        # move the restored dense tensor afterward.
        return (
            _LUT2_MAGIC_HADAMARD
            + struct.pack("<II", width, seed)
            + codebook_values.astype(np.float32, copy=False).tobytes()
            + _pack_2bit(indices)
        )
    if algo in {
        "groupwise_kmeans",
        "groupwise_kmeans_fp16",
        "groupwise_kmeans_residual",
        "groupwise_kmeans_salient",
        "groupwise_symmetric_fp16",
        "groupwise_input_fp16",
        "groupwise_input_residual",
        "groupwise_kmeans_activation",
        "groupwise_residual_activation",
    }:
        if layout.strip().lower() not in ("default", ""):
            raise ValueError("groupwise_kmeans currently requires the default layout")
        if algo in {
            "groupwise_kmeans_residual",
            "groupwise_kmeans_salient",
            "groupwise_input_residual",
            "groupwise_kmeans_activation",
            "groupwise_residual_activation",
        } and group_size > 256:
            raise ValueError("groupwise residual positions require group_size <= 256")
        feature_importance = (
            np.asarray(
                torch.as_tensor(importance).detach().float().cpu().numpy(),
                dtype=np.float32,
            ).reshape(-1)
            if algo in {
                "groupwise_kmeans_activation",
                "groupwise_residual_activation",
            }
            and importance is not None
            else None
        )
        activation_transpose = bool(
            feature_importance is not None
            and tensor.ndim == 2
            and feature_importance.size == tensor.shape[0]
            and feature_importance.size != tensor.shape[1]
        )
        encoded_flat = (
            tensor.detach().float().cpu().transpose(0, 1).contiguous().flatten().numpy()
            if algo in {"groupwise_input_fp16", "groupwise_input_residual"}
            and tensor.ndim == 2
            or activation_transpose
            else flat
        )
        codebooks = (
            _codebooks_groupwise_symmetric(encoded_flat, group_size=group_size)
            if algo == "groupwise_symmetric_fp16"
            else _codebooks_groupwise_kmeans(encoded_flat, group_size=group_size)
        )
        saliency_weights: np.ndarray | None = None
        if feature_importance is not None:
            if activation_transpose:
                saliency_weights = np.tile(feature_importance, int(tensor.shape[1]))
            elif tensor.ndim == 2 and feature_importance.size == tensor.shape[1]:
                saliency_weights = np.tile(feature_importance, int(tensor.shape[0]))
            elif feature_importance.size == encoded_flat.size:
                saliency_weights = feature_importance
            else:
                raise ValueError(
                    f"activation importance width mismatch: {feature_importance.size} "
                    f"for tensor shape {tuple(tensor.shape)}"
                )
            positive = saliency_weights[saliency_weights > 0]
            floor = float(np.median(positive)) * 1e-4 if positive.size else 1.0
            saliency_weights = np.maximum(saliency_weights, floor)
            if algo == "groupwise_kmeans_activation":
                codebooks = _refine_weighted_codebooks(
                    encoded_flat,
                    codebooks,
                    np.square(saliency_weights),
                    group_size,
                )
        if algo != "groupwise_kmeans":
            codebooks = codebooks.astype(np.float16).astype(np.float32)
        indices = _indices_groupwise(encoded_flat, codebooks, group_size)
        if algo in {
            "groupwise_kmeans_residual",
            "groupwise_kmeans_salient",
            "groupwise_input_residual",
            "groupwise_kmeans_activation",
            "groupwise_residual_activation",
        }:
            metadata = _residual_metadata(
                encoded_flat,
                codebooks.astype(np.float16),
                indices,
                group_size,
                salient=algo == "groupwise_kmeans_salient",
                saliency_weights=saliency_weights,
            )
            return (
                (
                    _LUT2_MAGIC_INPUT_RESIDUAL
                    if (
                        algo == "groupwise_input_residual" and tensor.ndim == 2
                    ) or activation_transpose
                    else _LUT2_MAGIC_GROUPED_RESIDUAL
                )
                + struct.pack("<I", int(group_size))
                + metadata
                + _pack_2bit(indices)
            )
        if algo in {
            "groupwise_kmeans_fp16",
            "groupwise_symmetric_fp16",
            "groupwise_input_fp16",
        }:
            return (
                (
                    _LUT2_MAGIC_INPUT_FP16
                    if algo == "groupwise_input_fp16" and tensor.ndim == 2
                    else _LUT2_MAGIC_GROUPED_FP16
                )
                + struct.pack("<I", int(group_size))
                + codebooks.astype(np.float16).tobytes()
                + _pack_2bit(indices)
            )
        return (
            _LUT2_MAGIC_GROUPED
            + struct.pack("<I", int(group_size))
            + codebooks.astype(np.float32, copy=False).tobytes()
            + _pack_2bit(indices)
        )
    cb = _build_codebook(flat, algo=algo)
    indices = _indices_lut2(torch.from_numpy(flat), cb)
    if layout.strip().lower() in ("flute", "flute_row"):
        if len(tensor.shape) != 2:
            raise ValueError("flute_row layout requires 2-D weight matrix")
        out_f, in_f = int(tensor.shape[0]), int(tensor.shape[1])
        packed_cols = (in_f + 3) // 4
        row_stride = ((packed_cols + 15) // 16) * 16
        if in_f % 4:
            padded = np.zeros((out_f, packed_cols * 4), dtype=np.uint8)
            padded[:, :in_f] = indices.reshape(out_f, in_f)
            indices = padded.ravel()
        rows = np.zeros((out_f, row_stride), dtype=np.uint8)
        rows[:, :packed_cols] = np.frombuffer(_pack_2bit(indices), dtype=np.uint8).reshape(out_f, packed_cols)
        return _LUT2_MAGIC_FLUTE + cb.tobytes() + rows.tobytes()
    return _LUT2_MAGIC + cb.tobytes() + _pack_2bit(indices)


def encode_trinity(tensor: torch.Tensor, *, level: int = zlib.Z_BEST_SPEED) -> bytes:
    """Per-tensor zlib (legacy); prefer ``encode_trinity_layer_bundle`` when layer_grouped."""
    inner = encode_trinity_lut2(tensor)
    compressed = zlib.compress(inner, level=level)
    return ANS_MAGIC + struct.pack("<I", len(inner)) + compressed


def encode_trinity_layer_bundle(
    lut2_blobs: list[bytes],
    *,
    level: int = zlib.Z_BEST_SPEED,
    compress: bool = True,
) -> tuple[bytes, list[tuple[int, int]]]:
    """
    Concatenate LUT2 payloads for one layer.

    ``compress=True`` (default): zlib once (TCL\\x01) — smallest disk.
    ``compress=False``: raw concat (TCL\\x02) — fastest decode on fast SSD.
    """
    parts: list[bytes] = []
    spans: list[tuple[int, int]] = []
    pos = 0
    for blob in lut2_blobs:
        spans.append((pos, len(blob)))
        parts.append(blob)
        pos += len(blob)
    uncompressed = b"".join(parts)
    if compress:
        compressed = zlib.compress(uncompressed, level=level)
        disk = TCL_MAGIC + struct.pack("<I", len(uncompressed)) + compressed
    else:
        disk = TCL_RAW_MAGIC + struct.pack("<I", len(uncompressed)) + uncompressed
    return disk, spans


def _open_trinity_layer_blob(data: bytes | memoryview) -> bytes | memoryview:
    if len(data) < 8:
        raise ValueError("trinity_layer blob too short")
    magic = bytes(data[:4])
    (uncompressed_len,) = struct.unpack("<I", data[4:8])
    if magic == TCL_RAW_MAGIC:
        uncompressed = memoryview(data)[8 : 8 + uncompressed_len]
        if len(uncompressed) != uncompressed_len:
            raise ValueError(
                f"trinity_layer raw length mismatch: {len(uncompressed)} vs {uncompressed_len}"
            )
        return uncompressed
    if magic == TCL_MAGIC:
        uncompressed = zlib.decompress(memoryview(data)[8:])
        if len(uncompressed) != uncompressed_len:
            raise ValueError(
                f"trinity_layer length mismatch: {len(uncompressed)} vs {uncompressed_len}"
            )
        return uncompressed
    raise ValueError("not a trinity_layer blob (expected TCL\\x01 or TCL\\x02)")


def decompress_trinity_layer_blob(data: bytes | memoryview) -> bytes:
    """Public compatibility helper returning owned bytes."""
    return bytes(_open_trinity_layer_blob(data))


class LayerZlibCache:
    """Retain at most one inflated layer; borrow raw bundles without copying."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._key: tuple[str, int, int, int] | None = None
        self._value: bytes | None = None

    def get_uncompressed(
        self, entry: TensorEntry, packed_layer: bytes | memoryview
    ) -> bytes | memoryview:
        if bytes(packed_layer[:4]) != TCL_MAGIC:
            return _open_trinity_layer_blob(packed_layer)
        key = (entry.shard_file, entry.layer_id, entry.offset, entry.length)
        with self._lock:
            if self._key == key and self._value is not None:
                return self._value
            value = _open_trinity_layer_blob(packed_layer)
            assert isinstance(value, bytes)
            self._key, self._value = key, value
            return value

    def evict(self, offset: int, length: int) -> None:
        with self._lock:
            if self._key is not None and self._key[-2:] == (offset, length):
                self._key, self._value = None, None


def entries_as_inner_lut2_slices(entries: list[TensorEntry]) -> list[TensorEntry]:
    """Map trinity_layer manifest offsets to inner uncompressed byte ranges."""
    from dataclasses import replace

    out: list[TensorEntry] = []
    for e in entries:
        if (e.dequant or "").strip().lower() == "trinity_layer" and e.inner_length > 0:
            out.append(replace(e, offset=e.inner_offset, length=e.inner_length))
        else:
            out.append(e)
    return out


def decode_trinity_layer_to_tensor(
    packed_layer: bytes | memoryview,
    entry: TensorEntry,
    cache: LayerZlibCache,
    device: torch.device,
    *,
    decode_device: torch.device | None = None,
) -> torch.Tensor:
    layer = cache.get_uncompressed(entry, packed_layer)
    io = entry.inner_offset
    ilen = entry.inner_length or entry.length
    blob = memoryview(layer)[io : io + ilen]
    return decode_trinity_lut2_to_tensor(
        blob, entry, device, decode_device=decode_device
    )


def decode_trinity_layer_span(
    packed_layer: bytes | memoryview,
    entries: list[TensorEntry],
    cache: LayerZlibCache,
    device: torch.device,
    *,
    decode_device: torch.device | None = None,
    timing: object | None = None,
) -> dict[str, torch.Tensor]:
    """One zlib decompress + batched LUT2 for all tensors in a layer."""
    if not entries:
        return {}
    layer = cache.get_uncompressed(entries[0], packed_layer)
    return decode_lut2_layer_from_span(
        layer,
        entries_as_inner_lut2_slices(entries),
        0,
        device,
        decode_device=decode_device,
        timing=timing,
    )


def decode_trinity_lut2_to_tensor(
    data: bytes | memoryview,
    entry: TensorEntry,
    device: torch.device,
    *,
    decode_device: torch.device | None = None,
) -> torch.Tensor:
    from rwkv_ssd.runtime.device import is_accelerator_device
    from rwkv_ssd.runtime.trinity_accel import (
        gather_grouped_lut2_packed_on_device,
        gather_lut2_packed_on_device,
        gather_lut2_on_device,
    )

    dec = decode_device or device
    if is_hadamard_lut2_blob(data):
        t = _decode_hadamard_lut2_cpu(data, entry)
        return t if device.type == "cpu" else t.to(device=device)
    if is_grouped_lut2_blob(data):
        if len(data) < 8:
            raise ValueError(f"grouped trinity_lut2 blob too short for {entry.name}")
        (group_size,) = struct.unpack("<I", data[4:8])
        if group_size <= 0:
            raise ValueError(f"invalid grouped trinity_lut2 group size for {entry.name}")
        groups = (entry.numel + group_size - 1) // group_size
        magic = bytes(data[:4])
        residual_magic = magic in {
            _LUT2_MAGIC_GROUPED_RESIDUAL,
            _LUT2_MAGIC_INPUT_RESIDUAL,
        }
        fp16_magic = magic in {
            _LUT2_MAGIC_GROUPED_FP16,
            _LUT2_MAGIC_INPUT_FP16,
        }
        record_bytes = 16 if residual_magic else (
            8 if fp16_magic else CODEBOOK_BYTES
        )
        codebook_end = 8 + groups * record_bytes
        if len(data) < codebook_end + (entry.numel + 3) // 4:
            raise ValueError(f"grouped trinity_lut2 payload short for {entry.name}")
        if magic == _LUT2_MAGIC_GROUPED:
            codebooks = np.frombuffer(
                data, dtype=np.float32, offset=8, count=groups * CODEBOOK_FLOATS
            ).reshape(groups, CODEBOOK_FLOATS)
        else:
            codebooks = np.ndarray(
                shape=(groups, CODEBOOK_FLOATS),
                dtype=np.float16,
                buffer=data,
                offset=8,
                strides=(record_bytes, 2),
            ).astype(np.float32)
        packed = memoryview(data)[codebook_end:]
        residual_positions = None
        residual_deltas = None
        if residual_magic:
            residual_positions = np.ndarray(
                shape=(groups, 2),
                dtype=np.uint8,
                buffer=data,
                offset=16,
                strides=(record_bytes, 1),
            )
            residual_deltas = np.ndarray(
                shape=(groups, 2),
                dtype=np.float16,
                buffer=data,
                offset=18,
                strides=(record_bytes, 2),
            ).astype(np.float32)
        if is_accelerator_device(dec):
            t = gather_grouped_lut2_packed_on_device(
                codebooks,
                packed,
                entry,
                dec,
                group_size=group_size,
                residual_positions=residual_positions,
                residual_deltas=residual_deltas,
                input_layout=magic
                in {_LUT2_MAGIC_INPUT_FP16, _LUT2_MAGIC_INPUT_RESIDUAL},
            )
            return t if t.device == device else t.to(device=device)
        t = _decode_grouped_lut2_cpu(
            codebooks,
            packed,
            entry,
            group_size,
            residual_positions=residual_positions,
            residual_deltas=residual_deltas,
        )
        if magic in {_LUT2_MAGIC_INPUT_FP16, _LUT2_MAGIC_INPUT_RESIDUAL} and len(entry.shape) == 2:
            t = t.reshape(entry.shape[1], entry.shape[0]).transpose(0, 1)
        # The helper already applies the manifest dtype.  The input-layout
        # transpose above is a view and avoids another cast.
        return t if device.type == "cpu" else t.to(device=device)
    codebook, idx_view, row_stride = _lut2_inner_view(data, entry)
    packed = np.frombuffer(idx_view, dtype=np.uint8)
    if is_accelerator_device(dec):
        if row_stride is not None:
            indices = _unpack_2bit_flute(
                idx_view, entry.numel, tuple(entry.shape), row_stride
            )
            if indices.max(initial=0) >= CODEBOOK_FLOATS:
                raise ValueError(f"trinity_lut2 index out of range for {entry.name}")
            t = gather_lut2_on_device(codebook, indices, entry, dec)
        else:
            need = (entry.numel + 3) // 4
            if packed.size < need:
                raise ValueError(f"trinity_lut2 indices short for {entry.name}")
            t = gather_lut2_packed_on_device(codebook, packed[:need], entry, dec)
        # A CPU caller can consume the returned weights immediately.
        return t if t.device == device else t.to(device=device)
    if row_stride is not None:
        indices = _unpack_2bit_flute(
            idx_view, entry.numel, tuple(entry.shape), row_stride
        )
        flat = np.empty(entry.numel, dtype=np.float32)
        flat[:] = codebook[indices]
        dt = dtype_from_entry(entry)
        t = torch.from_numpy(flat).reshape(entry.shape).to(dtype=dt)
        return t if device.type == "cpu" else t.to(device=device)
    need = (entry.numel + 3) // 4
    if packed.size < need:
        raise ValueError(f"trinity_lut2 indices short for {entry.name}")
    t = _gather_lut2(codebook, packed[:need], entry)
    return t if device.type == "cpu" else t.to(device=device)


def decode_trinity_lut2_to_bytes(data: bytes, entry: TensorEntry) -> bytes:
    t = decode_trinity_lut2_to_tensor(data, entry, torch.device("cpu"))
    dt = dtype_from_entry(entry)
    if dt == torch.bfloat16:
        return t.contiguous().view(torch.uint16).numpy().tobytes()
    return t.contiguous().numpy().tobytes()


def decode_trinity_to_tensor(
    data: bytes | memoryview,
    entry: TensorEntry,
    device: torch.device,
    *,
    decode_device: torch.device | None = None,
) -> torch.Tensor:
    if len(data) < len(ANS_MAGIC) + 4:
        raise ValueError(f"trinity blob too short for {entry.name}")
    if bytes(data[:4]) != ANS_MAGIC:
        raise ValueError(f"bad trinity magic for {entry.name}")
    (inner_len,) = struct.unpack("<I", data[4:8])
    inner = zlib.decompress(data[8:])
    if len(inner) != inner_len:
        raise ValueError(
            f"trinity inner length mismatch for {entry.name}: {len(inner)} vs {inner_len}"
        )
    return decode_trinity_lut2_to_tensor(
        inner, entry, device, decode_device=decode_device
    )


def decode_trinity_to_bytes(data: bytes, entry: TensorEntry) -> bytes:
    t = decode_trinity_to_tensor(data, entry, torch.device("cpu"))
    dt = dtype_from_entry(entry)
    if dt == torch.bfloat16:
        return t.contiguous().view(torch.uint16).numpy().tobytes()
    return t.contiguous().numpy().tobytes()


def packed_length_trinity_lut2(
    numel: int,
    *,
    codebook: str = "kmeans",
    group_size: int = 256,
    shape: tuple[int, ...] | list[int] | None = None,
) -> int:
    algo = codebook.strip().lower()
    if algo == "hadamard_kmeans":
        if shape is None or len(shape) != 2:
            raise ValueError("hadamard_kmeans length calculation requires a 2-D shape")
        width = _next_power_of_two(int(shape[1]))
        return 12 + CODEBOOK_BYTES + (int(shape[0]) * width + 3) // 4
    if algo in {
        "groupwise_kmeans",
        "groupwise_kmeans_fp16",
        "groupwise_kmeans_residual",
        "groupwise_kmeans_salient",
        "groupwise_symmetric_fp16",
        "groupwise_input_fp16",
        "groupwise_input_residual",
        "groupwise_kmeans_activation",
        "groupwise_residual_activation",
    }:
        if group_size <= 0:
            raise ValueError("group_size must be positive")
        groups = (numel + group_size - 1) // group_size
        record_bytes = 8 if algo in {
            "groupwise_kmeans_fp16",
            "groupwise_symmetric_fp16",
            "groupwise_input_fp16",
        } else CODEBOOK_BYTES
        return 8 + groups * record_bytes + (numel + 3) // 4
    return LUT2_HEADER_BYTES + (numel + 3) // 4


def packed_length_trinity(numel: int) -> int:
    return len(ANS_MAGIC) + 4 + packed_length_trinity_lut2(numel)


def storage_ratio_estimate(numel: int, *, fp16: bool = True) -> float:
    dense = numel * (2 if fp16 else 4)
    return dense / max(packed_length_trinity_lut2(numel), 1)


def decode_lut2_layer_from_span(
    raw: bytes | memoryview,
    entries: list[TensorEntry],
    base: int,
    device: torch.device,
    *,
    decode_device: torch.device | None = None,
    timing: object | None = None,
) -> dict[str, torch.Tensor]:
    """One ``.to(bfloat16)`` per layer; preallocated gather buffer (no concat churn)."""
    from rwkv_ssd.runtime.device import is_accelerator_device
    from rwkv_ssd.runtime.trinity_accel import decode_lut2_layer_on_accel

    if not entries:
        return {}
    dec = decode_device or device
    if is_accelerator_device(dec):
        blobs: list[tuple[bytes | memoryview, TensorEntry]] = []
        raw_view = memoryview(raw)
        for entry in entries:
            rel = entry.offset - base
            blobs.append((raw_view[rel : rel + entry.length], entry))
        return decode_lut2_layer_on_accel(
            blobs=blobs,
            decode_device=dec,
            output_device=device,
            timing=timing,
        )
    from rwkv_ssd.runtime.trinity_decode_fast import decode_lut2_layer_cpu_fast

    return decode_lut2_layer_cpu_fast(raw, entries, base, device)


def decode_entries_from_span(
    raw: bytes | memoryview,
    entries: list[TensorEntry],
    base: int,
    device: torch.device,
    *,
    decode_device: torch.device | None = None,
    timing: object | None = None,
    max_workers: int = 4,
) -> dict[str, torch.Tensor]:
    """
    Decode multiple packed tensors from one contiguous ``read_bytes_span``.

    Uses a thread pool for ``trinity`` (zlib releases the GIL) so layer loads
    amortize decompression better than per-tensor serial calls.
    """
    from concurrent.futures import ThreadPoolExecutor

    if not entries:
        return {}

    codecs = {(e.dequant or "none").strip().lower() for e in entries}
    if codecs == {"trinity_lut2"}:
        return decode_lut2_layer_from_span(
            raw,
            entries,
            base,
            device,
            decode_device=decode_device,
            timing=timing,
        )
    if codecs == {"trinity_layer"}:
        cache = LayerZlibCache()
        rel = entries[0].offset - base
        packed = raw[rel : rel + entries[0].length]
        return decode_trinity_layer_span(
            packed,
            entries,
            cache,
            device,
            decode_device=decode_device,
            timing=timing,
        )

    def _one(entry: TensorEntry) -> tuple[str, torch.Tensor]:
        rel = entry.offset - base
        blob = raw[rel : rel + entry.length]
        codec = (entry.dequant or "none").strip().lower()
        if codec == "trinity_lut2":
            t = decode_trinity_lut2_to_tensor(
                blob, entry, device, decode_device=decode_device
            )
        elif codec == "trinity":
            t = decode_trinity_to_tensor(
                blob, entry, device, decode_device=decode_device
            )
        else:
            raise ValueError(f"decode_entries_from_span: unexpected codec {codec!r}")
        return entry.name, t

    if codecs <= {"trinity"} and len(entries) > 1 and max_workers > 1:
        out: dict[str, torch.Tensor] = {}
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for name, tensor in pool.map(_one, entries):
                out[name] = tensor
        return out

    return dict(_one(e) for e in entries)


TrinityCodec = Literal["trinity_lut2", "trinity", "trinity_layer"]
