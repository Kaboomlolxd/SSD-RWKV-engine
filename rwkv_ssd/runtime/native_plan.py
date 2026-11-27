"""Pack-bound RWKV-7 tensor-metadata plans for native layer-streaming startup."""
from __future__ import annotations

import hashlib
import argparse
import json
import os
from pathlib import Path
import struct
from typing import BinaryIO

NATIVE_MAGIC = 0x67676D66
PLAN_MAGIC = 0x706B7772
PLAN_VERSION = 1
PLAN_HEADER = struct.Struct("<6I")
PLAN_BINDING_BYTES = 96
MAX_PLAN_BYTES = 1024 * 1024


def _digest(path: Path) -> bytes:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.digest()


def _copy_exact(src: BinaryIO, dst: BinaryIO, size: int) -> bytes:
    data = src.read(size)
    if len(data) != size:
        raise ValueError("truncated native checkpoint metadata")
    dst.write(data)
    return data


def _pack_files(root: Path) -> tuple[Path, Path]:
    manifest = root / "manifest.json"
    raw = json.loads(manifest.read_text(encoding="utf-8"))
    if (raw.get("weights_file", "weights.bin") != "weights.bin"
            or "weights_files" in raw
            or any(entry.get("shard_file") or entry.get("stripes") for entry in raw["tensors"])):
        raise ValueError("native plans currently require a single weights.bin file")
    return manifest, root / "weights.bin"


def create_native_plan(native_checkpoint: str | Path, pack_dir: str | Path, output: str | Path) -> Path:
    """Copy only native tensor headers/names, binding the plan to one complete pack.

    The checkpoint is parsed sequentially, but its tensor-value payloads are
    skipped. This reduces deployed *plan-file size*; it makes no RAM or I/O
    performance claim. Creating a plan requires the original native file once.
    """
    source = Path(native_checkpoint)
    root = Path(pack_dir).resolve()
    manifest, weights = _pack_files(root)
    if not source.is_file() or not manifest.is_file() or not weights.is_file():
        raise FileNotFoundError("native checkpoint, manifest.json, and weights.bin are required")
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    temporary = target.with_name(target.name + ".partial")
    if temporary.exists():
        raise FileExistsError(temporary)

    with source.open("rb") as inp, temporary.open("xb") as out:
        header_bytes = _copy_exact(inp, out, PLAN_HEADER.size)
        magic, version, vocab, width, layers, dtype = PLAN_HEADER.unpack(header_bytes)
        if magic != NATIVE_MAGIC or version not in (100, 101) or dtype != 1 or not (0 < layers <= 256):
            raise ValueError("expected a version 100/101 FP16 rwkv.cpp checkpoint")
        meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
        if (vocab, width, layers) != (
            int(meta["vocab_size"]), int(meta["n_embd"]), int(meta["n_layer"])
        ):
            raise ValueError("checkpoint dimensions do not match the pack metadata")
        out.seek(0)
        out.write(PLAN_HEADER.pack(PLAN_MAGIC, version, vocab, width, layers, dtype))
        out.seek(PLAN_HEADER.size)
        out.write(struct.pack("<I", PLAN_VERSION))
        out.write(_digest(manifest) + _digest(weights))
        out.write(bytes(32))  # Reserved metadata digest, filled after parsing.
        metadata = hashlib.sha256()
        metadata.update(header_bytes)

        seen: set[str] = set()
        while True:
            record_header = inp.read(12)
            if not record_header:
                break
            if len(record_header) != 12:
                raise ValueError("truncated tensor header")
            rank, name_len, tensor_type = struct.unpack("<3I", record_header)
            if rank not in (1, 2, 3) or not (0 < name_len < 64) or tensor_type not in (0, 1):
                raise ValueError("unsupported tensor metadata")
            out.write(record_header)
            dims = _copy_exact(inp, out, 4 * rank)
            shape = struct.unpack(f"<{rank}I", dims)
            if any(d == 0 or d > 1_048_576 for d in shape):
                raise ValueError("tensor dimension outside plan limits")
            name_raw = _copy_exact(inp, out, name_len)
            name = name_raw.decode("utf-8")
            if name in seen:
                raise ValueError(f"duplicate tensor name: {name}")
            seen.add(name)
            metadata.update(record_header + dims + name_raw)
            count = 1
            for dim in shape:
                count *= dim
            inp.seek(count * (4 if tensor_type == 0 else 2), 1)
            if inp.tell() > source.stat().st_size:
                raise ValueError(f"truncated tensor payload after {name}")
        if not seen:
            raise ValueError("checkpoint contains no tensor records")
        if out.tell() > MAX_PLAN_BYTES:
            raise ValueError("native plan exceeds maximum size")
        # The third digest seals the ordered source metadata represented by
        # this plan; the two preceding digests bind it to pack files.
        out.seek(PLAN_HEADER.size + 4 + 64)
        out.write(metadata.digest())
    os.rename(temporary, target)
    return target


def verify_native_plan_binding(
    plan_path: str | Path,
    pack_dir: str | Path,
    *,
    verified_weight_sha256: str | None = None,
) -> dict[str, int]:
    """Validate the plan's pack identity and record framing before native use."""
    plan = Path(plan_path)
    root = Path(pack_dir).resolve()
    manifest, weights = _pack_files(root)
    plan_size = plan.stat().st_size
    if plan_size > MAX_PLAN_BYTES:
        raise ValueError("native plan exceeds maximum size")
    with plan.open("rb") as stream:
        raw_header = stream.read(PLAN_HEADER.size)
        if len(raw_header) != PLAN_HEADER.size:
            raise ValueError("truncated native plan header")
        magic, version, vocab, width, layers, dtype = PLAN_HEADER.unpack(raw_header)
        if magic != PLAN_MAGIC or version not in (100, 101) or dtype != 1 or not (0 < layers <= 256):
            raise ValueError("not a supported FP16 RWKV plan")
        plan_version_raw = stream.read(4)
        binding = stream.read(PLAN_BINDING_BYTES)
        if len(plan_version_raw) != 4 or struct.unpack("<I", plan_version_raw)[0] != PLAN_VERSION:
            raise ValueError("unsupported native plan version")
        if len(binding) != PLAN_BINDING_BYTES:
            raise ValueError("truncated native plan binding")
        manifest_digest = _digest(manifest)
        weight_digest = (
            bytes.fromhex(verified_weight_sha256)
            if verified_weight_sha256 is not None
            else _digest(weights)
        )
        if len(weight_digest) != 32 or binding[:32] != manifest_digest or binding[32:64] != weight_digest:
            raise ValueError("native plan is bound to a different pack manifest or weight file")
        metadata = hashlib.sha256()
        # Reconstruct the source metadata digest and validate complete framing.
        metadata.update(PLAN_HEADER.pack(NATIVE_MAGIC, version, vocab, width, layers, dtype))
        names: set[str] = set()
        count_records = 0
        while stream.tell() < plan_size:
            record_header = stream.read(12)
            if len(record_header) != 12:
                raise ValueError("truncated native plan tensor header")
            rank, name_len, tensor_type = struct.unpack("<3I", record_header)
            if rank not in (1, 2, 3) or not (0 < name_len < 64) or tensor_type not in (0, 1):
                raise ValueError("invalid native plan tensor metadata")
            dims = stream.read(4 * rank)
            if len(dims) != 4 * rank:
                raise ValueError("truncated native plan dimensions")
            shape = struct.unpack(f"<{rank}I", dims)
            if any(d == 0 or d > 1_048_576 for d in shape):
                raise ValueError("native plan dimension outside limits")
            name_raw = stream.read(name_len)
            if len(name_raw) != name_len:
                raise ValueError("truncated native plan tensor name")
            name = name_raw.decode("utf-8")
            if name in names:
                raise ValueError("duplicate tensor name in native plan")
            names.add(name)
            metadata.update(record_header + dims + name_raw)
            count_records += 1
        if metadata.digest() != binding[64:96] or not names:
            raise ValueError("native plan metadata digest mismatch")
        return {"vocab_size": vocab, "embedding_width": width, "layers": layers,
                "tensor_records": count_records, "plan_bytes": plan_size}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("create", help="create a plan from an FP16 native file")
    make.add_argument("--checkpoint", type=Path, required=True)
    make.add_argument("--pack", type=Path, required=True)
    make.add_argument("--output", type=Path, required=True)
    check = sub.add_parser("verify", help="verify a plan against a pack")
    check.add_argument("--plan", type=Path, required=True)
    check.add_argument("--pack", type=Path, required=True)
    args = parser.parse_args()
    result = (
        {"plan": str(create_native_plan(args.checkpoint, args.pack, args.output))}
        if args.command == "create"
        else verify_native_plan_binding(args.plan, args.pack)
    )
    print(json.dumps(result, indent=2))
