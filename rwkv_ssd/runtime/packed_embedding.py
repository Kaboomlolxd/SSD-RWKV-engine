"""Bounded row lookup in the existing grouped U8 embedding format."""
from __future__ import annotations

from collections.abc import Callable
import struct

import numpy as np
import torch

from rwkv_ssd.runtime.manifest import TensorEntry
from rwkv_ssd.runtime.pack_codec import (
    SCALE_U8_GROUPED_MAGIC,
    _decode_grouped_u8_values,
    dtype_from_entry,
)


class PackedEmbedding:
    """Decode just the requested rows, using the dense path's dtype rounding."""

    def __init__(self, read: Callable[[int, int], bytearray], entry: TensorEntry,
                 group: int) -> None:
        self._read = read
        self._dtype = dtype_from_entry(entry)
        self._height, self._width = map(int, entry.shape)
        self._group = group
        self._scale_row = self._width // group * 8
        self._quant_offset = 8 + self._height * self._scale_row

    @classmethod
    def open(cls, read: Callable[[int, int], bytearray],
             entry: TensorEntry) -> PackedEmbedding | None:
        if (entry.dequant != "scale_u8_grouped" or len(entry.shape) != 2
                or min(entry.shape) <= 0 or entry.stripes or entry.shard_file):
            return None
        if entry.length < 8:
            raise ValueError(f"truncated grouped U8 embedding: {entry.name}")
        magic, group = struct.unpack("<4sI", read(0, 8))
        if magic != SCALE_U8_GROUPED_MAGIC or group <= 0:
            raise ValueError(f"invalid grouped U8 embedding header: {entry.name}")
        groups = (entry.numel + group - 1) // group
        if entry.length != 8 + groups * 8 + entry.numel:
            raise ValueError(f"invalid grouped U8 embedding size: {entry.name}")
        if entry.shape[1] % group:
            return None
        return cls(read, entry, group)

    def rows(self, ids: np.ndarray) -> np.ndarray:
        if ids.ndim != 1 or ids.dtype.kind not in "iu":
            raise ValueError("embedding row IDs must be a vector of integers")
        if ids.size and (int(ids.min()) < 0 or int(ids.max()) >= self._height):
            raise ValueError("token id is outside the provider vocabulary")
        out = np.empty((ids.size, self._width), dtype=np.float32)
        seen: dict[int, int] = {}
        for i, token in enumerate(ids):
            row = int(token)
            if row in seen:
                out[i] = out[seen[row]]
                continue
            scales = np.frombuffer(self._read(8 + row * self._scale_row, self._scale_row),
                                   dtype=np.float32).reshape(-1, 2)
            quant = np.frombuffer(self._read(self._quant_offset + row * self._width, self._width),
                                  dtype=np.uint8)
            values = _decode_grouped_u8_values(quant, scales, self._group)
            out[i] = torch.from_numpy(values).to(self._dtype).to(torch.float32).numpy()
            seen[row] = i
        return out
