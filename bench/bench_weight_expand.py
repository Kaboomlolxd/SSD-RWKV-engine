"""Measure the read budget needed to pay for packed weights on one real matrix."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
import zlib

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rwkv_ssd.runtime.io_mmap import MmapWeightStore
from rwkv_ssd.runtime.manifest import Manifest
from rwkv_ssd.runtime.rwkv7_weights import prepare_rwkv7_tensor_for_z
from rwkv_ssd.runtime.tensor_loader import tensor_from_bytes
from rwkv_ssd.runtime.trinity_accel import gather_lut2_byte_table_on_device
from rwkv_ssd.runtime.trinity_codec import _lut2_inner_view, decode_trinity_lut2_to_tensor, encode_trinity_lut2


def measure(fn, sync, repeats):
    value = fn()
    sync()
    del value
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        value = fn()
        sync()
        samples.append((time.perf_counter() - start) * 1000)
        del value
    return samples


def zlib_planes(raw):
    """Lossless byte shuffle baseline, not the ZipNN/NeuZip codecs."""
    pairs = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 2)
    frames = tuple(zlib.compress(pairs[:, lane].tobytes(), level=1) for lane in range(2))

    def restore():
        result = bytearray(len(raw))
        for lane, frame in enumerate(frames):
            result[lane::2] = zlib.decompress(frame)
        return result

    return 8 + sum(map(len, frames)), restore


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.cpu_threads)
    device = torch.device(args.device)
    cpu = torch.device("cpu")
    accel = None if device.type == "cpu" else getattr(torch, device.type)
    if accel is not None and not accel.is_available():
        raise RuntimeError(f"requested {device.type} is unavailable")
    sync = (lambda: accel.synchronize(device)) if accel is not None else lambda: None
    manifest = Manifest.load(args.pack)
    entry = next((entry for entry in manifest.tensors if entry.name == args.tensor), None)
    if (entry is None or entry.dtype != "bfloat16" or len(entry.shape) != 2
            or (entry.dequant or "none") != "none" or entry.shard_file or entry.stripes
            or entry.length > 64 * 1024 * 1024 or manifest.weights_path.suffix == ".zst"):
        raise ValueError("choose one raw BF16 matrix, at most 64 MiB, in an unsharded pack")
    with MmapWeightStore(manifest.weights_path) as source:
        raw = source.read_bytearray_span(entry.offset, entry.length)
    weight = tensor_from_bytes(raw, entry, cpu, borrow_writable=True)
    packed = encode_trinity_lut2(weight, codebook="kmeans")
    lut_entry = replace(entry, dequant="trinity_lut2", length=len(packed), offset=0)
    lossless_bytes, restore = zlib_planes(raw)
    if restore() != raw:
        raise RuntimeError("byte plane round trip failed")

    def prepare(weight):
        # Match the canonical Arc projection layout. On CPU, ordinary dense
        # streaming can use views, so report that policy when CPU is selected.
        return prepare_rwkv7_tensor_for_z(entry.name, weight,
                                         tile_transpose=device.type == "xpu",
                                         preserve_strides=device.type == "cpu")

    paths = {
        "raw_bf16": (len(raw), lambda: tensor_from_bytes(raw, entry, device, borrow_writable=True)),
        "zlib_byte_planes_cpu": (lossless_bytes, lambda: tensor_from_bytes(
            restore(), entry, device, borrow_writable=True)),
        "lut2_cpu": (len(packed), lambda: decode_trinity_lut2_to_tensor(
            packed, lut_entry, device, decode_device=cpu)),
    }
    if accel is not None:
        paths["lut2_device"] = (len(packed), lambda: decode_trinity_lut2_to_tensor(
            packed, lut_entry, device, decode_device=device))
        codebook, indices, row_stride = _lut2_inner_view(packed, lut_entry)
        assert row_stride is None
        paths["lut2_device_byte_table"] = (len(packed), lambda: gather_lut2_byte_table_on_device(
            codebook, indices, lut_entry, device))
    records = {}
    for name, (size, stage) in paths.items():
        samples = measure(lambda: prepare(stage()), sync, args.samples)
        records[name] = {"bytes": size, "bits_per_weight": 8 * size / entry.numel,
                         "prepare_ms": statistics.median(samples), "samples_ms": samples}

    raw_ms = records["raw_bf16"]["prepare_ms"]
    test_rates = (0.5, 1.0, 2.0, 4.0)
    for row in records.values():
        excess_ms = row["prepare_ms"] - raw_ms
        row["extra_prepare_ms"] = excess_ms
        row["serial_break_even_read_GB_s"] = (
            (len(raw) - row["bytes"]) / (1e6 * excess_ms) if excess_ms > 0 else None
        )
        row["projected_serial_ms_by_read_GB_s"] = {
            str(rate): row["prepare_ms"] + row["bytes"] / (rate * 1e6) for rate in test_rates
        }
    approx = decode_trinity_lut2_to_tensor(packed, lut_entry, cpu)
    ref = weight.float()
    residual = ref - approx.float()
    rel = (residual.norm() / ref.norm().clamp_min(1e-20)).item()
    parity = {}
    if accel is not None:
        for name in ("lut2_device", "lut2_device_byte_table"):
            parity[name] = torch.equal(approx, paths[name][1]().cpu())
    return {
        "scope": "one preloaded projection, synchronized preparation; no physical disk or end-to-end generation timing",
        "pack": str(args.pack), "manifest_sha256": hashlib.sha256((args.pack / "manifest.json").read_bytes()).hexdigest(),
        "tensor": entry.name, "shape": entry.shape, "torch": torch.__version__,
        "device": str(device), "device_name": accel.get_device_name(device) if accel else None,
        "cpu_threads": args.cpu_threads, "records": records, "lossless_roundtrip_exact": True,
        "lut2_relative_weight_error": rel, "lut2_cpu_device_weights_equal": parity,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--tensor", default="blocks.5.ffn.key.weight")
    parser.add_argument("--device", choices=("cpu", "xpu", "cuda"), default="cpu")
    parser.add_argument("--samples", type=int, choices=range(2, 13), default=5)
    parser.add_argument("--cpu-threads", type=int, choices=range(1, 33), default=8)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("use a fresh report path")
    # Keep the reference implementation in the A/B even if the caller uses
    # the new decoder during regular inference.
    os.environ.pop("RWKV_XPU_LUT2_BYTE_TABLE", None)
    report = run(args)
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(args.report)


if __name__ == "__main__":
    main()
