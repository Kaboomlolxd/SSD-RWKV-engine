from dataclasses import replace
import struct

import numpy as np
import pytest
import torch

from rwkv_ssd.runtime.manifest import TensorEntry
from rwkv_ssd.runtime.pack_codec import encode_scale_u8_grouped, decode_scale_u8_grouped_to_tensor
from rwkv_ssd.runtime.packed_embedding import PackedEmbedding


def packed(dtype="bfloat16", group=4, width=16):
    generator = torch.Generator().manual_seed(382)
    original = torch.randn(5, width, generator=generator).to(getattr(torch, dtype))
    original[1, :group] = -0.25
    raw = bytearray(encode_scale_u8_grouped(original, group_size=group))
    entry = TensorEntry("emb.weight", 0, dtype, [5, width], 0, len(raw),
                        4096, "streamed", "scale_u8_grouped")
    calls = []

    def read(offset, length):
        calls.append((offset, length))
        assert 0 <= offset <= offset + length <= len(raw)
        return raw[offset:offset + length]

    return entry, raw, read, calls


@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32"])
def test_packed_embedding_rows_match_dense_cast_exactly(dtype):
    entry, raw, read, calls = packed(dtype)
    dense = decode_scale_u8_grouped_to_tensor(raw, entry, torch.device("cpu")).float().numpy()
    handle = PackedEmbedding.open(read, entry)
    assert handle is not None
    assert calls == [(0, 8)]
    ids = np.array([4, 0, 4, 1, 0], dtype=np.int64)
    assert handle.rows(ids).tobytes() == dense[ids].tobytes()
    assert len(calls) == 7  # Two slices per unique row, plus the header.
    assert handle.rows(np.zeros(0, dtype=np.int32)).shape == (0, entry.shape[1])
    for invalid in (np.array([-1]), np.array([5]), np.array([[1]]), np.array([1.5])):
        with pytest.raises(ValueError):
            handle.rows(invalid)
    assert len(calls) == 7


def test_packed_embedding_fallback_and_corrupt_header():
    entry, raw, read, calls = packed(group=4, width=15)
    assert PackedEmbedding.open(read, replace(entry, shard_file="shard.bin")) is None
    assert PackedEmbedding.open(read, replace(entry, dequant="none")) is None
    assert calls == []
    assert PackedEmbedding.open(read, entry) is None  # Groups intersect row boundaries.
    assert calls == [(0, 8)]
    with pytest.raises(ValueError, match="size"):
        PackedEmbedding.open(read, replace(entry, length=len(raw) - 1))
    struct.pack_into("<I", raw, 4, 0)
    with pytest.raises(ValueError, match="header"):
        PackedEmbedding.open(read, entry)
