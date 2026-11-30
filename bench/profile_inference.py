"""Profile one existing pack, with separate baseline, Python and Torch runs."""

from __future__ import annotations

import argparse
import cProfile
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import pstats
import subprocess
import sys
import time
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rwkv_ssd.runtime.config import EngineConfig
from rwkv_ssd.runtime.engine import InferenceEngine


REQUEST = "rwkv_ssd::request"
TOP = 18
MAX_TIMELINE_EVENTS = 12_000


def linux_read_bytes() -> int | None:
    try:
        rows = Path("/proc/self/io").read_text(encoding="ascii").splitlines()
        return next(int(row.split()[1]) for row in rows if row.startswith("read_bytes:"))
    except (OSError, StopIteration, ValueError):
        return None


def evict_pack_pages(paths):
    for path in paths:
        with path.open("rb") as pack_file:
            # Colab may still have dirty pages from pack creation. The kernel
            # can only discard clean pages in response to DONTNEED.
            os.fsync(pack_file.fileno())
            os.posix_fadvise(pack_file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


@contextmanager
def disk_snapshot(instance: str | None):
    """Sample cumulative physical reads with Windows PDH."""
    if instance is None:
        yield None
        return
    if sys.platform != "win32":
        raise ValueError("--physical-disk requires Windows")
    import ctypes as ct
    from ctypes import wintypes as w

    class RawCounter(ct.Structure):
        _fields_ = [
            ("status", w.DWORD), ("timestamp", w.FILETIME),
            ("first", ct.c_int64), ("second", ct.c_int64), ("multiple", w.DWORD),
        ]

    dll = ct.WinDLL("pdh")

    def bind(name, *args):
        fn = getattr(dll, name)
        fn.argtypes, fn.restype = args, w.LONG
        return fn

    def check(status):
        if status:
            raise OSError(f"PDH status 0x{status & 0xFFFFFFFF:08x}")

    collect = bind("PdhCollectQueryData", w.HANDLE)
    get_raw = bind("PdhGetRawCounterValue", w.HANDLE, ct.POINTER(w.DWORD), ct.POINTER(RawCounter))
    close = bind("PdhCloseQuery", w.HANDLE)
    open_query = bind("PdhOpenQueryW", w.LPCWSTR, ct.c_size_t, ct.POINTER(w.HANDLE))
    add = bind("PdhAddEnglishCounterW", w.HANDLE, w.LPCWSTR, ct.c_size_t, ct.POINTER(w.HANDLE))
    query = w.HANDLE()
    check(open_query(None, 0, ct.byref(query)))
    try:
        counters = {}
        for name in ("Disk Read Bytes/sec", "Disk Reads/sec"):
            counter = w.HANDLE()
            check(add(query, rf"\PhysicalDisk({instance})\{name}", 0, ct.byref(counter)))
            counters[name] = counter

        def snapshot():
            check(collect(query))
            result = {}
            for name, counter in counters.items():
                raw = RawCounter()
                check(get_raw(counter, None, ct.byref(raw)))
                if raw.status not in (0, 1):
                    raise OSError(f"Invalid disk counter {name}: {raw.status}")
                result[name] = raw.first  # The raw samples are cumulative, despite the counter names.
            return result

        yield snapshot
    finally:
        close(query)


@contextmanager
def annotate_engine(deep: bool = False):
    """Add markers only to this benchmark process and only for the Torch pass."""
    from rwkv_ssd.backends import albatross, albatross_2607, rwkv7_batch, rwkv7_forward
    from rwkv_ssd.runtime import rwkv7_linear, trinity_accel, trinity_codec, weight_provider
    from rwkv_ssd.runtime.weight_provider import ManifestWeightProvider as Provider

    def annotate(fn, label):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            with torch.profiler.record_function(f"rwkv_ssd::{label}"):
                return fn(*args, **kwargs)
        return wrapped

    with ExitStack() as stack:
        targets = [
            (Provider, "_read_layer_span_bytes", "read_layer_span"),
            (Provider, "_read_packed_bytes", "read_tensor"),
            (Provider, "_decode_from_layer_raw", "decode_or_stage_layer"),
            (Provider, "prepare_layer_for_z", "prepare_layout"),
            (rwkv7_forward, "_prefill_streaming_tokens", "prefill_prompt"),
            (rwkv7_forward, "forward_one_streaming", "single_token_forward"),
            (rwkv7_forward, "sample_torch", "sample_token"),
            (albatross, "sample_torch", "sample_token"),
            (albatross.AlbatrossBackend, "prefill_text", "albatross_prefill"),
            (albatross.AlbatrossBackend, "decode_greedy", "albatross_decode"),
        ]
        if deep:
            targets += [
                (Provider, "load_layer_tensors_dense", "load_dense_layer"),
                (albatross.AlbatrossBackend, "_load_globals", "albatross_load_globals"),
                (albatross.AlbatrossBackend, "_encode", "albatross_tokenize"),
                (albatross.AlbatrossBackend, "_clone_runtime_state", "albatross_clone_state"),
                (albatross.AlbatrossBackend, "_layer_step", "albatross_token_forward"),
                (albatross._AlbatrossAdapter, "zero_state", "albatross_zero_state"),
                (albatross._AlbatrossAdapter, "embed", "albatross_embedding"),
                (albatross._AlbatrossAdapter, "embed_tokens", "albatross_prefill_embedding"),
                (albatross._AlbatrossAdapter, "forward_layer", "albatross_layer_forward"),
                (albatross_2607.Albatross2607, "_prepare_block", "albatross_prepare_block"),
                (albatross._AlbatrossAdapter, "logits", "albatross_output_head"),
                (Provider, "load_layer_tensors", "load_decode_layer"),
                (Provider, "load_layer_tensors_materialized", "load_prefill_layer"),
                (rwkv7_forward, "inject_layer_into_z", "attach_weights"),
                (rwkv7_batch, "inject_layer_into_z", "attach_weights"),
                (rwkv7_forward, "_remember_rwkv7_state", "publish_state"),
                (rwkv7_forward, "_evict_layer_from_z", "release_weights"),
                (rwkv7_linear, "matvec_z_or_lut", "projection"),
                (trinity_codec, "_open_trinity_layer_blob", "trinity_open_frame"),
                (trinity_codec, "_lut2_inner_view", "trinity_parse_lut2"),
                (trinity_codec, "decode_lut2_layer_from_span", "trinity_decode_layer"),
                (trinity_accel, "_upload_lut2_byte_table", "trinity_copy_packed"),
                (trinity_accel, "_expand_lut2_byte_table", "trinity_expand_byte_lut"),
                (trinity_accel, "_decode_lut2_layer_byte_table", "trinity_expand_layer_byte_lut"),
                (trinity_accel, "_decode_plain_lut2_slab", "trinity_expand_layer_plain_lut2"),
                (trinity_accel, "decode_lut2_layer_on_accel", "trinity_dispatch_layer_lut2"),
                (trinity_accel, "_unpack_2bit_packed_on_device", "trinity_unpack_legacy"),
                (trinity_accel, "_expand_grouped_lut2_int32", "trinity_expand_grouped_int32"),
                (weight_provider, "raw_layer_to_device", "upload_raw_layer_slab"),
                (weight_provider, "tensor_from_bytes", "upload_or_view_tensor"),
            ]
        for target, attr, label in targets:
            stack.enter_context(patch.object(target, attr, annotate(getattr(target, attr), label)))
        yield


def request(engine, args, sync, read_disk=None):
    sync()
    before = read_disk() if read_disk else None
    device = engine.device
    allocator = getattr(torch, device.type, None) if device.type != "cpu" else None
    allocated = getattr(allocator, "memory_allocated", None)
    reset_peak = getattr(allocator, "reset_peak_memory_stats", None)
    start_allocated = allocated(device) if callable(allocated) else None
    if callable(reset_peak):
        reset_peak(device)
    start, cpu_start = time.perf_counter(), time.process_time()
    ids = engine.generate_tokens(args.prompt, greedy=True, temperature=0.0)
    sync()
    wall_s, process_cpu_s = time.perf_counter() - start, time.process_time() - cpu_start
    after = read_disk() if read_disk else None
    m = engine.metrics
    rows = [asdict(row) for row in m.layers]
    stage_fields = (
        "read_ms", "staging_ms", "weight_decode_ms", "weight_layout_ms", "weight_inject_ms",
        "h2d_ms", "decode_device_ms", "d2h_ms", "compute_ms", "prefetch_wait_ms",
    )
    stages = {name: sum(row[name] for row in rows) for name in stage_fields}
    counts = ("bytes_read", "chunk_reads", "layer_cache_hits", "prefetch_hits", "disk_cache_hits")
    by_layer = defaultdict(lambda: dict.fromkeys((*stage_fields, *counts, "rows"), 0))
    for row in rows:
        layer = by_layer[row["layer_id"]]
        for name in (*stage_fields, *counts):
            layer[name] += row[name]
        layer["rows"] += 1
    result = {
        "ids": ids,
        "prompt_tokens": m.prompt_tokens,
        "wall_s": wall_s, "process_cpu_s": process_cpu_s,
        "prefill_s": m.prefill_wall_s, "decode_s": m.decode_wall_s,
        "reported_decode_tokens_per_s": len(ids) / m.decode_wall_s if m.decode_wall_s else None,
        "logical_provider_bytes": m.streamed_bytes,
        "native_upload_bytes": m.native_upload_bytes,
        "cache_writes_submitted": m.cache_write_submits,
        "token_latencies_ms": m.token_latencies_ms,
        "time_to_first_token_s": m.ttft_s,
        "decode_layer_bytes": sum(row["bytes_read"] for row in rows),
        "decode_read_calls": sum(row["chunk_reads"] for row in rows),
        "process_rss_bytes": m.process_rss_bytes,
        "process_rss_peak_observed_bytes": m.process_rss_peak_bytes,
        "model_weight_bytes_in_z": m.z_bytes,
        "provider_cache_bytes": m.provider_cache_bytes,
        "timed_layer_rows": len(rows), "layer_host_ms": stages,
        "layers": [{"id": lid, **by_layer[lid]} for lid in sorted(by_layer)],
    }
    peak_allocated = getattr(allocator, "max_memory_allocated", None)
    peak_reserved = getattr(allocator, "max_memory_reserved", None)
    current_reserved = getattr(allocator, "memory_reserved", None)
    if callable(allocated):
        end_allocated = allocated(device)
        peak = peak_allocated(device) if callable(peak_allocated) else None
        result["device_memory"] = {
            "allocator": device.type,
            "allocated_before_bytes": start_allocated,
            "allocated_after_bytes": end_allocated,
            "peak_allocated_bytes": peak,
            "peak_extra_allocated_bytes": max(0, peak - start_allocated)
            if peak is not None and start_allocated is not None else None,
            "reserved_after_bytes": current_reserved(device) if callable(current_reserved) else None,
            "peak_reserved_bytes": peak_reserved(device) if callable(peak_reserved) else None,
        }
    if before is not None and after is not None:
        result["physical_disk_delta"] = {name: after[name] - before[name] for name in after}
    return result


def python_profile(run):
    profiler = cProfile.Profile()
    result = profiler.runcall(run)
    stats = pstats.Stats(profiler)

    def rows(index):
        return [
            {"location": f"{Path(path).name}:{line}:{name}", "calls": counts[1],
             "self_ms": counts[2] * 1000, "inclusive_ms": counts[3] * 1000}
            for (path, line, name), counts in
            sorted(stats.stats.items(), key=lambda item: item[1][index], reverse=True)[:TOP]
        ]

    return {"wall_s": result["wall_s"], "ids": result["ids"],
            "by_self_time": rows(2), "by_inclusive_time": rows(3)}


def merge_intervals(intervals):
    merged = []
    for start, stop in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
        else:
            merged.append((start, stop))
    return merged


def interval_ms(intervals):
    return sum((stop - start) for start, stop in intervals) / 1000


def intersection_ms(left, right):
    """Duration shared by two sorted interval unions on the trace clock."""
    i = j = 0
    total = 0.0
    while i < len(left) and j < len(right):
        start, end = left[i]
        other_start, other_end = right[j]
        total += max(0.0, min(end, other_end) - max(start, other_start))
        if end <= other_end:
            i += 1
        else:
            j += 1
    return total / 1000


def spread_sample(rows, limit):
    if limit <= 0:
        return []
    if len(rows) <= limit:
        return rows
    if limit == 1:
        return rows[-1:]
    return [rows[i * (len(rows) - 1) // (limit - 1)] for i in range(limit)]


def profile_device(profiler, device_type, with_timeline, *, deep=False):
    events = profiler.events()
    marker = next(event for event in events if event.name == REQUEST)
    start, end = marker.time_range.start, marker.time_range.end
    gpu = defaultdict(list)
    kernels = defaultdict(lambda: [0, 0.0])
    attributed = defaultdict(lambda: [0, 0.0])
    host_by_stage = defaultdict(lambda: [0, 0.0])
    hot_shapes = defaultdict(lambda: [0, 0.0])
    host_windows = defaultdict(list)
    markers, other_events = [], []
    for event in events:
        left = max(start, event.time_range.start)
        right = min(end, event.time_range.end)
        if right <= left:
            continue
        device = event.device_type.name
        is_gpu = device == device_type.upper() and device != "CPU"
        name = event.name
        if device == "CPU" and (event.kernels or deep) and not event.is_async:
            parent = event.cpu_parent
            stage = None
            while parent is not None:
                if parent.name.startswith("rwkv_ssd::"):
                    stage = parent.name
                    break
                parent = parent.cpu_parent
            for kernel in event.kernels:
                counts = attributed[(stage, name, kernel.name)]
                counts[0] += 1
                counts[1] += kernel.duration
            if deep and not name.startswith("rwkv_ssd::"):
                key = (stage, name)
                host_by_stage[key][0] += 1
                host_by_stage[key][1] += event.self_cpu_time_total
                if event.input_shapes and (name in ("aten::copy_", "aten::mm", "aten::bmm", "aten::addmm")
                                           or event.kernels):
                    shape = tuple(tuple(dims) for dims in event.input_shapes)
                    counts = hot_shapes[(stage, name, shape, bool(event.kernels))]
                    counts[0] += 1
                    counts[1] += (
                        sum(kernel.duration for kernel in event.kernels)
                        if event.kernels else event.self_cpu_time_total
                    )
        if is_gpu:
            lowered = name.lower()
            category = ("copy" if "memcpy" in lowered or "memcopy" in lowered else
                        "fill" if "memset" in lowered or "memfill" in lowered else "kernel")
            gpu[category].append((left, right))
            record = kernels[(category, name)]
            record[0] += 1
            record[1] += right - left
        elif name.startswith("rwkv_ssd::"):
            category = "engine"
            if deep and name != REQUEST:
                host_windows[name.removeprefix("rwkv_ssd::")].append((left, right))
        elif "synchroniz" in name.lower() or name in ("aten::item", "aten::_local_scalar_dense"):
            category = "wait or scalar"
        else:
            continue
        if with_timeline:
            bucket = markers if category == "engine" else other_events
            bucket.append({
                    "name": name[:220], "cat": category, "ph": "X",
                    "ts": round(left - start, 3), "dur": round(right - left, 3),
                    "pid": 2 if is_gpu else 1,
                    "tid": getattr(event, "device_resource_id", 0) if is_gpu else event.thread,
            })
    avg = profiler.key_averages()

    def cpu_row(event):
        return {"name": event.key[:260], "calls": event.count,
                "self_cpu_ms": event.self_cpu_time_total / 1000,
                "inclusive_cpu_ms": event.cpu_time_total / 1000}

    device_windows = merge_intervals(span for spans in gpu.values() for span in spans)
    device_ms = interval_ms(device_windows)
    result = {
        "request_marker_ms": (end - start) / 1000,
        "device_events": sum(map(len, gpu.values())),
        "device_active_union_ms": device_ms if gpu else None,
        "device_busy_union_by_category_ms": {key: interval_ms(merge_intervals(spans)) for key, spans in gpu.items()},
        "top_device_events": [
            {"category": cat, "name": name[:260], "calls": counts[0], "sum_ms": counts[1] / 1000}
            for (cat, name), counts in sorted(kernels.items(), key=lambda item: -item[1][1])[:TOP]
        ],
        "top_device_attributions": [
            {"stage": stage, "host_op": name[:220], "device_op": kernel[:260],
             "calls": counts[0], "sum_ms": counts[1] / 1000}
            for (stage, name, kernel), counts in sorted(attributed.items(), key=lambda item: -item[1][1])[:TOP]
        ],
        "top_host_ops": [cpu_row(event) for event in
                         sorted(avg, key=lambda item: -item.self_cpu_time_total)[:TOP]],
        "engine_markers": [cpu_row(event) for event in avg if event.key.startswith("rwkv_ssd::")],
        "host_wait_ops": [cpu_row(event) for event in avg if
                          "synchroniz" in event.key.lower() or event.key == "aten::item"],
    }
    if with_timeline:
        # Preserve engine markers when possible and keep the tail of decode.
        markers.sort(key=lambda row: row["ts"])
        other_events.sort(key=lambda row: row["ts"])
        timeline = spread_sample(markers, MAX_TIMELINE_EVENTS).copy()
        timeline.extend(spread_sample(other_events, MAX_TIMELINE_EVENTS - len(timeline)))
        timeline.sort(key=lambda row: row["ts"])
        result["timeline_events"] = len(timeline)
        result["timeline_omitted_events"] = len(markers) + len(other_events) - len(timeline)
    if deep:
        def top(counter):
            return sorted(counter.items(), key=lambda item: -item[1][1])[:TOP]

        result["top_host_ops_by_engine_stage"] = [
            {"stage": stage, "name": name[:260], "calls": counts[0], "self_cpu_ms": counts[1] / 1000}
            for (stage, name), counts in top(host_by_stage)
        ]
        result["hot_input_shapes"] = [
            {"stage": stage, "name": name[:260], "input_shapes": shape,
             "calls": counts[0], "time_kind": "device_sum" if is_device else "host_self",
             "sum_ms": counts[1] / 1000}
            for (stage, name, shape, is_device), counts in top(hot_shapes)
        ]
        result["device_event_counts"] = {key: len(spans) for key, spans in gpu.items()}
        if device_windows:
            gaps = []
            cursor = start
            for left, right in device_windows:
                if cursor < left:
                    gaps.append((cursor, left))
                cursor = right
            if cursor < end:
                gaps.append((cursor, end))
            read_windows = host_windows["read_layer_span"] + host_windows["read_tensor"]
            if read_windows:
                host_windows["all_provider_reads"] = read_windows
            result["device_no_recorded_activity_ms"] = interval_ms(gaps)
            result["device_activity_overlap_by_stage"] = []
            for stage, spans in host_windows.items():
                merged = merge_intervals(spans)
                result["device_activity_overlap_by_stage"].append({
                    "stage": stage, "wall_union_ms": interval_ms(merged),
                    "with_recorded_device_activity_ms": intersection_ms(merged, device_windows),
                    "without_recorded_device_activity_ms": intersection_ms(merged, gaps),
                })
            result["longest_device_activity_gaps"] = [
                {"start_ms": (a - start) / 1000, "duration_ms": (b - a) / 1000}
                for a, b in sorted(gaps, key=lambda span: span[0] - span[1])[:TOP]
            ]
        else:
            result["device_no_recorded_activity_ms"] = None
    return result, timeline if with_timeline else []


def write(path, report):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "xpu", "cuda"), required=True)
    parser.add_argument("--backend", default="chatrwkv", choices=("chatrwkv", "rwkvcpp", "albatross"))
    parser.add_argument("--strategy", help="Default: DEVICE bf16")
    parser.add_argument("--checkpoint")
    parser.add_argument("--mode", choices=("streaming", "partial", "resident"), default="streaming")
    parser.add_argument("--residency-profile", type=Path)
    parser.add_argument("--io-backend", default="mmap")
    parser.add_argument("--physical-disk", help="Optional Windows PhysicalDisk instance, e.g. '0 C:' or '_Total'")
    parser.add_argument("--prompt", default="The weather today is")
    parser.add_argument("--tokens", type=int, default=3)
    parser.add_argument("--warmup", type=int, choices=range(4), default=1)
    parser.add_argument("--baseline-runs", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--skip-python", action="store_true")
    parser.add_argument("--skip-torch", action="store_true")
    parser.add_argument("--deterministic", action="store_true",
                        help="Request deterministic Torch operations in this benchmark process")
    parser.add_argument("--deep", action="store_true", help="Add input shapes and host ops by engine stage to the Torch capture")
    parser.add_argument("--io-detail", action="store_true", help="Separate pass timing store calls, sizes and repeat ranges")
    parser.add_argument("--cold-pack", action="store_true",
                        help="On Linux, advise eviction of pack pages before each unprofiled baseline")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--timeline", type=Path, help="Optional bounded Perfetto JSON with engine markers and device events")
    args = parser.parse_args()
    if not 1 <= args.tokens <= 8 or not 1 <= len(args.prompt) <= 256:
        parser.error("the short probe accepts 1–8 decode tokens and 1–256 prompt characters")
    if args.report.exists() or (args.timeline and (args.timeline.exists() or args.timeline.resolve() == args.report.resolve())):
        parser.error("output paths must be distinct and must not already exist")
    if args.timeline and args.skip_torch:
        parser.error("--timeline requires the Torch pass")
    if args.deep and args.skip_torch:
        parser.error("--deep requires the Torch pass")
    if args.cold_pack and (
        sys.platform != "linux" or not hasattr(os, "posix_fadvise")
        or args.io_backend != "pread" or args.mode != "streaming"
    ):
        parser.error("--cold-pack requires Linux and --mode streaming --io-backend pread")
    if sys.platform == "win32" and not args.skip_torch and os.environ.get("RWKV_PROFILE_WORKER") != "1":
        # Some Windows Torch wheels fail in profiler DLL cleanup. Keep
        # that worker separate and account for its real exit status.
        env = dict(os.environ, RWKV_PROFILE_WORKER="1")
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], env=env)
        if proc.returncode and proc.returncode & 0xFFFFFFFF == 0xC0000409 and args.report.is_file():
            try:
                result = json.loads(args.report.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                result = {}
            trace = result.get("torch_profile", {})
            if (result.get("ids_match_all_passes") and trace.get("request_marker_ms", 0) > 0
                    and (args.device == "cpu" or trace.get("device_events", 0) > 0)):
                print("Windows Torch profiler failed during shutdown (0xC0000409); completed report retained.",
                      file=sys.stderr, flush=True)
                return
        raise SystemExit(proc.returncode)

    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    config = EngineConfig(
        pack_dir=args.pack, backend=args.backend, device=args.device,
        strategy=args.strategy or f"{args.device} bf16", checkpoint_path=args.checkpoint,
        mode=args.mode, residency_profile=args.residency_profile, max_tokens=args.tokens,
        cache_format="none", decode_disk_cache="0", prefetch_enabled=False,
        io_backend=args.io_backend,
    )
    report = {"torch": torch.__version__, "pack": str(args.pack.resolve()), "backend": args.backend,
              "mode": config.mode, "strategy": config.strategy, "prompt": args.prompt,
              "decode_tokens_requested": args.tokens, "warmup_requests": args.warmup,
              "requested_io_backend": args.io_backend, "physical_disk_instance": args.physical_disk,
              "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
    started = time.perf_counter()
    with InferenceEngine(config) as engine, disk_snapshot(args.physical_disk) as read_disk:
        device = engine.device
        if device.type != args.device:
            raise RuntimeError(f"Requested {args.device}, engine selected {device}; refusing to profile fallback")
        sync = (lambda: getattr(torch, device.type).synchronize(device)) if device.type != "cpu" else lambda: None
        sync()
        report.update(device=str(device), load_s=time.perf_counter() - started,
                      effective_io_backend=config.io_backend, effective_mode=config.mode,
                      prefetch=config.prefetch_enabled, torch_cpu_threads=torch.get_num_threads(),
                      manifest_sha256=hashlib.sha256((config.pack_dir / "manifest.json").read_bytes()).hexdigest())
        report["device_name"] = (
            getattr(torch, device.type).get_device_name(device) if device.type != "cpu" else None
        )
        provider = None
        if config.backend == "chatrwkv" and config.mode != "resident":
            provider = engine._get_or_create_streaming_provider(model_z=engine.backend._model.z)
            report["layout_views"] = provider.stream_weight_views
            report["borrow_stream_weights"] = provider.borrow_stream_weights
            report["tiled_stream_transpose"] = provider.tiled_stream_transpose
            report["reuse_host_span"] = provider.reuse_host_span
        elif config.backend == "albatross":
            started = time.perf_counter()
            provider = engine._get_or_create_pack_provider()
            sync()
            report["provider_prepare_s"] = time.perf_counter() - started
            report["albatross_variant"] = engine.backend.variant
            report["albatross_wkv_mode"] = engine.backend.wkv_mode
            report["albatross_gpu_cache_limit_bytes"] = engine.backend._adapter.gpu_cache_limit_bytes
        if provider is not None:
            report["raw_accelerator_slab"] = provider._raw_accelerator_slab
            report["raw_accelerator_slab_max_bytes"] = provider._raw_accelerator_slab_max_bytes
        report["deep"] = args.deep
        print(f"Loaded {device}. Running {args.warmup} warmup and {args.baseline_runs} baseline request(s).", flush=True)
        run = lambda: request(engine, args, sync)
        for _ in range(args.warmup):
            run()
        if args.cold_pack and (config.mode != "streaming" or config.io_backend != "pread"):
            raise RuntimeError("Cold pack profiling requires the effective pread streaming path")
        report["baseline"] = []
        for _ in range(args.baseline_runs):
            if args.cold_pack:
                evict_pack_pages(engine.manifest.shard_files or [engine.manifest.weights_path])
            before = linux_read_bytes() if sys.platform == "linux" else None
            row = request(engine, args, sync, read_disk)
            if config.backend == "albatross":
                row["albatross_gpu_cache_bytes"] = engine.backend._adapter.gpu_cache_bytes
            if before is not None:
                after = linux_read_bytes()
                if after is not None:
                    row["linux_process_storage_read_bytes"] = after - before
            report["baseline"].append(row)
        if args.cold_pack:
            report["page_cache_policy"] = "Advisory pack eviction via POSIX_FADV_DONTNEED before each baseline."
        if config.backend == "albatross":
            logits = engine.backend.probe_logits()
            if logits is not None:
                logits = logits.float().reshape(-1)
                finite = bool(torch.isfinite(logits).all().item())
                report["final_logits"] = {"finite": finite}
                if finite:
                    top = logits.topk(min(5, logits.numel()))
                    report["final_logits"].update(top_ids=top.indices.tolist(), top_values=top.values.tolist())
        if args.io_detail:
            from profile_io_detail import capture_io

            print("Capturing storage call sizes and latency tails.", flush=True)
            report["io_detail"] = capture_io(engine, lambda: request(engine, args, sync, read_disk), engine.manifest)
        if not args.skip_python:
            print("Profiling Python call times.", flush=True)
            report["python"] = python_profile(run)
        if not args.skip_torch:
            activity = torch.profiler.ProfilerActivity
            activities = [activity.CPU]
            if device.type != "cpu":
                gpu_activity = getattr(activity, device.type.upper())
                if gpu_activity not in torch.profiler.supported_activities():
                    raise RuntimeError(f"Torch profiler has no {device.type} activity support. Use --skip-torch for host timing.")
                activities.append(gpu_activity)
            print("Capturing Torch operations and device activity.", flush=True)
            with annotate_engine(deep=args.deep), torch.profiler.profile(
                activities=activities, record_shapes=args.deep,
            ) as profiler:
                with torch.profiler.record_function(REQUEST):
                    traced = run()
            report["torch_profile"], timeline = profile_device(
                profiler, device.type, bool(args.timeline), deep=args.deep,
            )
            report["torch_profile"].update(wall_s=traced["wall_s"], ids=traced["ids"])
            if args.timeline:
                write(args.timeline, {"traceEvents": timeline})
        reference = report["baseline"][0]["ids"]
        if provider is not None:
            report["raw_accelerator_slab_layer_loads_total"] = (
                provider._raw_accelerator_slab_layer_loads
            )
        report["ids_match_all_passes"] = (
            all(row["ids"] == reference for row in report["baseline"])
            and all(report[section]["ids"] == reference
                    for section in ("io_detail", "python", "torch_profile") if section in report)
        )
    write(args.report, report)
    print(f"Report: {args.report}", flush=True)


if __name__ == "__main__":
    main()
