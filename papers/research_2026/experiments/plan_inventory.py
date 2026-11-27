"""Count exact native FP16 container headers/names without reading tensor payloads.

This is an offline format audit, not an executable alternative checkpoint.
"""
import argparse
from collections import Counter
import hashlib
import json
from math import prod
from pathlib import Path
import struct


def inventory(path):
    size = path.stat().st_size
    metadata = bytearray()
    names = set()
    counts = Counter()
    values = 0
    with path.open("rb") as reader:
        def grab(n):
            data = reader.read(n)
            if len(data) != n:
                raise ValueError("Truncated native metadata")
            metadata.extend(data)
            return data

        magic, version, vocab, width, layers, dtype = struct.unpack("<6I", grab(24))
        if magic != 0x67676D66 or version not in (100, 101) or dtype != 1:
            raise ValueError("Expected rwkv.cpp FP16 container")
        while reader.tell() < size:
            rank, n, kind = struct.unpack("<3I", grab(12))
            if rank not in (1, 2, 3) or kind not in (0, 1) or not 0 < n < 4096:
                raise ValueError("Unsupported tensor record")
            shape = struct.unpack(f"<{rank}I", grab(4 * rank))
            name = grab(n).decode("utf-8")
            if name in names or min(shape) == 0:
                raise ValueError("Repeated name or zero dimension")
            names.add(name)
            counts[("fp32", "fp16")[kind]] += 1
            span = prod(shape) * (4, 2)[kind]
            if reader.tell() + span > size:
                raise ValueError("Truncated tensor")
            reader.seek(span, 1)
            values += span
    if values + len(metadata) != size or not names:
        raise ValueError("Inconsistent accounting")
    return dict(file=path.name, file_bytes=size, vocab=vocab, width=width, layers=layers,
                records_by_native_type=dict(counts), header_and_name_bytes=len(metadata),
                tensor_value_bytes=values, metadata_sha256=hashlib.sha256(metadata).hexdigest())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", type=Path, nargs="+")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    result = json.dumps([inventory(p) for p in args.inputs], indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as out:
            out.write(result)
    print(result, end="")
