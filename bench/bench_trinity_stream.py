"""Compare raw and zlib Trinity frames, serial reads and bounded read-ahead."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rwkv_ssd.runtime.io_mmap import MmapWeightStore
from rwkv_ssd.runtime.manifest import Manifest
from rwkv_ssd.runtime.rwkv7_weights import prepare_rwkv7_tensor_for_z
from rwkv_ssd.runtime.tensor_loader import tensor_from_bytes
from rwkv_ssd.runtime.trinity_codec import (
    LayerZlibCache, decode_trinity_layer_span, encode_trinity_layer_bundle, encode_trinity_lut2,
)

MAX_SCRATCH = 64 * 1024**2


def write_frames(out, source, entries):
    variants = {"raw": [], "zlib": []}
    nbytes = 0
    for pair in entries:
        blobs = []
        for entry in pair:
            dense = tensor_from_bytes(source.read_bytearray_span(entry.offset, entry.length),
                                      entry, torch.device("cpu"), borrow_writable=True)
            blobs.append(encode_trinity_lut2(dense, codebook="kmeans"))
            del dense
        for name in variants:
            contents, spans = encode_trinity_layer_bundle(blobs, compress=name == "zlib")
            offset = out.tell()
            if offset + len(contents) > MAX_SCRATCH:
                raise ValueError("temporary frames exceed the 64 MiB cap")
            out.write(contents)
            variants[name].append([replace(entry, dequant="trinity_layer", offset=offset,
                                            length=len(contents), inner_offset=start, inner_length=length)
                                   for entry, (start, length) in zip(pair, spans, strict=True)])
        nbytes += sum(e.length for e in pair)
    return variants, nbytes


def trial(store, groups, *, cpu, device, decode_device, sync, prefetch, collect=False):
    cache = LayerZlibCache()
    waits, reads, stage, compute = [], [], [], []
    outputs = []
    x = torch.ones((1, groups[0][0].shape[1]), dtype=torch.bfloat16, device=device)
    sync()

    def read(group, target):
        start = time.perf_counter()
        dest = memoryview(target)[:group[0].length]
        store.read_span_into(group[0].offset, dest)
        return dest, (time.perf_counter() - start) * 1e3

    scratch = [bytearray(max(group[0].length for group in groups)) for _ in range(2 if prefetch else 1)]
    with ThreadPoolExecutor(max_workers=1) as worker:
        start = time.perf_counter()
        next_read = worker.submit(read, groups[0], scratch[0]) if prefetch else None
        for i, pair in enumerate(groups):
            begin = time.perf_counter()
            blob, read_ms = next_read.result() if next_read else read(pair, scratch[0])
            waits.append((time.perf_counter() - begin) * 1e3)
            reads.append(read_ms)
            next_read = worker.submit(read, groups[i+1], scratch[1-i%2]) if prefetch and i+1 < len(groups) else None

            begin = time.perf_counter()
            tensors = decode_trinity_layer_span(blob, pair, cache, device, decode_device=decode_device)
            key, val = [prepare_rwkv7_tensor_for_z(e.name, tensors[e.name], tile_transpose=device.type == "xpu")
                        for e in pair]
            sync()
            stage.append((time.perf_counter() - begin) * 1e3)
            begin = time.perf_counter()
            y = torch.relu(x @ key).square() @ val
            sync()
            compute.append((time.perf_counter() - begin) * 1e3)
            if collect:
                outputs.append(y.to(cpu))
            del tensors, key, val, blob, y
        wall = (time.perf_counter() - start) * 1e3
    return {"wall_ms": wall, "read_wait_ms": sum(waits), "read_worker_ms": sum(reads),
            "stage_ms": sum(stage), "ffn_ms": sum(compute), "host_slots_bytes": sum(map(len, scratch))}, outputs


@torch.inference_mode()
def run(args):
    torch.set_num_threads(8)
    cpu, device = torch.device("cpu"), torch.device(args.device)
    sync = (lambda: torch.xpu.synchronize(device)) if args.device == "xpu" else (lambda: None)
    manifest = Manifest.load(args.pack)
    by_name = {e.name: e for e in manifest.tensors}
    pairs = [[by_name[f"blocks.{i}.ffn.{kind}.weight"] for kind in ("key", "value")] for i in args.blocks]
    dense_bytes = sum(e.length for pair in pairs for e in pair)
    if dense_bytes > 256 * 1024**2 or any(e.dtype != "bfloat16" or e.dequant != "none" or e.shard_file
           or e.stripes for pair in pairs for e in pair) or manifest.weights_path.suffix == ".zst":
        raise ValueError("choose plain BF16 FFNs, at most 256 MiB total source data")
    with tempfile.TemporaryDirectory(prefix="rwkv_trinity_probe_", dir=args.pack.resolve().parent) as scratch:
        path = Path(scratch) / "frames.bin"
        with MmapWeightStore(manifest.weights_path) as source, path.open("wb") as out:
            frames, source_bytes = write_frames(out, source, pairs)
        cases = [(variant, ahead, decode) for variant in frames for ahead in (False, True)
                 for decode in (("cpu", "legacy", "byte") if device.type == "xpu" else ("cpu",))]
        results = {case: [] for case in cases}
        ref = None
        peak_file = path.stat().st_size
        with MmapWeightStore(path) as store:
            for repeat in range(args.samples + 1):
                for variant, ahead, decode in (cases if repeat % 2 == 0 else reversed(cases)):
                    os.environ["RWKV_XPU_LUT2_BYTE_TABLE"] = "1" if decode == "byte" else "0"
                    timings, outputs = trial(store, frames[variant], cpu=cpu, device=device,
                                             decode_device=cpu if decode == "cpu" else device,
                                             sync=sync, prefetch=ahead, collect=(repeat == 0))
                    if repeat == 0:
                        if ref is None:
                            ref = outputs
                        elif not all(torch.equal(x, y) for x, y in zip(ref, outputs, strict=True)):
                            raise RuntimeError(f"FFN output mismatch: {variant}, {ahead}, {decode}")
                    else:
                        results[variant, ahead, decode].append(timings)
    return {"scope": "warm mmap reads of temporary layer frames plus synchronized decode, layout and FFN; not full generation or cold SSD",
            "device": args.device, "pack": str(args.pack), "blocks": args.blocks,
            "dense_source_bytes": source_bytes, "scratch_file_peak_bytes": peak_file,
            "exact_ffn_parity": True, "packed_bytes": {k: sum(pair[0].length for pair in v) for k,v in frames.items()},
            "runs": [{"bundle": k[0], "read_ahead": k[1], "decoder": k[2],
                      "median": {f: statistics.median(r[f] for r in rows) for f in rows[0]}, "samples": rows}
                      for k, rows in results.items()]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "xpu"), default="xpu")
    p.add_argument("--blocks", type=int, nargs="+", default=[3, 4, 5, 6])
    p.add_argument("--samples", type=int, choices=range(2, 11), default=5)
    args = p.parse_args()
    if args.report.exists() or not 2 <= len(set(args.blocks)) == len(args.blocks) <= 8:
        p.error("use a new report path and two to eight distinct block numbers")
    report = run(args)
    with args.report.open("x", encoding="utf-8") as target:
        json.dump(report, target, indent=2, allow_nan=False)
        target.write("\n")
    print(args.report)
