"""Profile the local HTTP-to-engine path against one existing model pack.

The capture starts after HTTP headers arrive and includes body read/JSON parse,
request handling, scheduling, generation, and response serialization/write. It
uses one loopback request and writes one small JSON report; it never writes a
model, cache, or decoded sidecar.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import cProfile
from functools import wraps
import hashlib
from http.client import HTTPConnection
from http.server import HTTPServer
import json
import pstats
from pathlib import Path
import statistics
import sys
import threading
import time
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import serve
from app.serve import CTX, InferenceHandler, RequestScheduler, ServerStats
from rwkv_ssd.runtime.config import EngineConfig
from rwkv_ssd.runtime.engine import InferenceEngine
from profile_inference import annotate_engine, disk_snapshot, profile_device, write


TOP = 30
_thread_state = threading.local()


class RequestProfile:
    def __init__(self) -> None:
        self.rows: dict[str, dict[str, float | int]] = {}
        self.stack: list[list[float | str]] = []
        self.failure: str | None = None
        self.cprofile = cProfile.Profile()
        self.torch_profile = None
        self.torch_summary: dict[str, object] | None = None
        self.torch_timeline: list[dict[str, object]] = []
        self.torch_analysis_error: str | None = None
        self.wall_s = 0.0
        self.process_cpu_s = 0.0
        self.trace_analysis_s = 0.0
        self.trace_finalization_s = 0.0
        self.allocator_before: int | None = None

    @contextmanager
    def span(self, label: str):
        started = time.perf_counter()
        row = self.rows.setdefault(label, {"calls": 0, "inclusive_ms": 0.0, "exclusive_ms": 0.0})
        row["calls"] = int(row["calls"]) + 1
        frame: list[float | str] = [label, started, 0.0]
        self.stack.append(frame)
        try:
            yield
        finally:
            elapsed = time.perf_counter() - started
            child_s = float(frame[2])
            frame[2] = float(frame[2]) + elapsed
            self.stack.pop()
            row["inclusive_ms"] = float(row["inclusive_ms"]) + elapsed * 1000.0
            row["exclusive_ms"] = float(row["exclusive_ms"]) + max(0.0, elapsed - child_s) * 1000.0
            if self.stack:
                self.stack[-1][2] = float(self.stack[-1][2]) + elapsed


def profiled(label: str):
    """Wrap one service function with a per-request wall-time span and marker."""
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            state = getattr(_thread_state, "profile", None)
            if state is None:
                return fn(*args, **kwargs)
            with state.span(label), torch.profiler.record_function(f"rwkv_ssd::http::{label}"):
                return fn(*args, **kwargs)
        return wrapped
    return decorate


class TimedReader:
    """Measure socket body reads while preserving the handler's file API."""
    def __init__(self, source, state: RequestProfile):
        self._source, self._state = source, state

    def read(self, *args, **kwargs):
        with self._state.span("http.body_read"):
            return self._source.read(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._source, name)


def _python_rows(profile: cProfile.Profile) -> list[dict[str, object]]:
    stats = pstats.Stats(profile)
    result = []
    for (path, line, name), values in sorted(stats.stats.items(), key=lambda item: item[1][3], reverse=True)[:TOP]:
        result.append({
            "location": f"{Path(path).name}:{line}:{name}",
            "calls": values[1],
            "self_ms": values[2] * 1000.0,
            "inclusive_ms": values[3] * 1000.0,
        })
    return result


def _engine_metric_summary(metrics) -> dict[str, object] | None:
    if not isinstance(metrics, dict):
        return None
    layers = metrics.get("layers")
    layers = layers if isinstance(layers, list) else []
    fields = (
        "read_ms", "staging_ms", "h2d_ms", "decode_device_ms", "d2h_ms",
        "compute_ms", "bubble_ms", "prefetch_wait_ms",
    )
    return {
        key: metrics.get(key)
        for key in (
            "prompt_tokens", "tokens_generated", "total_wall_s", "prefill_wall_s",
            "decode_wall_s", "ttft_s", "tok_s", "streamed_bytes",
            "native_upload_bytes", "process_rss_bytes", "process_rss_peak_bytes",
            "engine_stages_ms",
        )
    } | {
        "layer_rows": len(layers),
        "host_stage_totals_ms": {
            name: sum(float(row.get(name, 0.0) or 0.0) for row in layers if isinstance(row, dict))
            for name in fields
        },
        "logical_layer_bytes": sum(
            int(row.get("bytes_read", 0) or 0) for row in layers if isinstance(row, dict)
        ),
        "layers": layers,
    }


def _patched_service_spans(stack: list[patch]):
    targets = [
        (serve, "_authorized", "http.auth"),
        (serve, "_render_chat_prompt", "http.prompt_render"),
        (serve, "_json_response", "http.response_write"),
        (serve, "_write_json_result", "http.response_format"),
        (serve, "_run_generate", "service.generation_dispatch"),
        (serve.RequestScheduler, "acquire", "service.scheduler_wait"),
    ]
    for owner, name, label in targets:
        original = getattr(owner, name)
        item = patch.object(owner, name, profiled(label)(original))
        item.start()
        stack.append(item)
    from rwkv_ssd.runtime import runtime_intelligence
    original = runtime_intelligence.admit_request
    item = patch.object(runtime_intelligence, "admit_request", profiled("service.admission")(original))
    item.start()
    stack.append(item)
    # This benchmark issues exactly one request. Wrapping loads here separates
    # JSON parsing from body-read time without changing the production handler.
    original_loads = json.loads
    item = patch.object(json, "loads", profiled("http.json_parse")(original_loads))
    item.start()
    stack.append(item)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "xpu", "cuda"), required=True)
    parser.add_argument("--backend", default="chatrwkv", choices=("chatrwkv", "rwkvcpp", "albatross"))
    parser.add_argument("--strategy")
    parser.add_argument("--checkpoint")
    parser.add_argument("--mode", choices=("streaming", "partial", "resident"), default="streaming")
    parser.add_argument("--io-backend", default="mmap")
    parser.add_argument("--prompt", default="The weather today is")
    parser.add_argument("--tokens", type=int, default=2)
    parser.add_argument("--warmup", type=int, choices=range(4), default=1,
                        help="unprofiled loopback requests before the captured request (default: 1)")
    parser.add_argument("--baseline-runs", type=int, choices=range(1, 5), default=2,
                        help="unprofiled loopback requests before tracing (default: 2)")
    parser.add_argument("--physical-disk", help="Optional Windows PhysicalDisk instance, e.g. '0 C:' or '_Total'")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--timeline", type=Path, help="Optional bounded Perfetto JSON trace for the captured request")
    args = parser.parse_args()
    if not 1 <= args.tokens <= 8 or not 1 <= len(args.prompt) <= 256:
        parser.error("the local HTTP probe accepts 1–8 output tokens and 1–256 prompt characters")
    if args.report.exists() or (args.timeline and (args.timeline.exists() or args.timeline.resolve() == args.report.resolve())):
        parser.error("report and timeline paths must be distinct and must not already exist")

    config = EngineConfig(
        pack_dir=args.pack, backend=args.backend, device=args.device,
        strategy=args.strategy or f"{args.device} bf16", checkpoint_path=args.checkpoint,
        mode=args.mode, max_tokens=args.tokens, cache_format="none", decode_disk_cache="0",
        prefetch_enabled=False, io_backend=args.io_backend,
    )
    report: dict[str, object] = {
        "pack": str(args.pack.resolve()), "backend": config.backend, "requested_device": args.device,
        "mode": config.mode, "prompt": args.prompt, "tokens_requested": args.tokens,
        "warmup_requests_requested": args.warmup,
        "baseline_runs_requested": args.baseline_runs,
        "strategy": config.strategy, "effective_io_backend": config.io_backend,
        "scope": "one loopback POST from body read through response write; server request-line/header parsing and worker child internals are outside this capture",
        "physical_disk_instance": args.physical_disk,
        "physical_disk_counter_scope": "system-wide cumulative counters sampled immediately around the profiled request",
        "torch": torch.__version__,
        "manifest_sha256": hashlib.sha256((config.pack_dir / "manifest.json").read_bytes()).hexdigest(),
    }

    startup = cProfile.Profile()
    started = time.perf_counter()

    def load_engine():
        instance = InferenceEngine(config)
        instance.load()
        return instance

    engine = startup.runcall(load_engine)
    report["engine_startup_s"] = time.perf_counter() - started
    report["startup_python_top"] = _python_rows(startup)
    if engine.device.type != args.device:
        engine.close()
        raise RuntimeError(f"Requested {args.device}, engine selected {engine.device}; refusing to profile fallback")

    CTX.engine = engine
    CTX.worker_pool = None
    CTX.shared_queue = None
    CTX.lightning_url = None
    CTX.cors = False
    CTX.api_key = None
    CTX.max_body_bytes = 4 * 1024 * 1024
    CTX.request_timeout_s = 120.0
    CTX.scheduler = RequestScheduler(max_concurrent=1, max_queue=8)
    CTX.stats = ServerStats()
    # Serve the one HTTP request synchronously on this profiling thread.
    # Arc's Windows Torch profiler requires device-event collection on the
    # same thread that registered Kineto's XPU client.
    server = HTTPServer(("127.0.0.1", 0), InferenceHandler)
    host, port = server.server_address
    state = RequestProfile()
    device = engine.device
    torch_api = getattr(torch, device.type)
    sync = (lambda: torch_api.synchronize(device)) if device.type != "cpu" else lambda: None

    def exchange(payload: bytes) -> tuple[int, bytes, float]:
        client_result: dict[str, object] = {}
        started = time.perf_counter()

        def send_request() -> None:
            try:
                client = HTTPConnection(host, port, timeout=180)
                client.request("POST", "/generate", body=payload,
                               headers={"Content-Type": "application/json"})
                incoming = client.getresponse()
                client_result["status"] = incoming.status
                client_result["body"] = incoming.read()
                client.close()
            except BaseException as exc:
                client_result["error"] = exc

        client_thread = threading.Thread(target=send_request, name="profile-http-client", daemon=True)
        client_thread.start()
        server.handle_request()
        client_thread.join(timeout=180)
        if client_thread.is_alive():
            raise TimeoutError("loopback HTTP client did not finish")
        if "error" in client_result:
            raise client_result["error"]
        return int(client_result["status"]), bytes(client_result["body"]), time.perf_counter() - started

    allocated = getattr(torch_api, "memory_allocated", None)
    reset_peak = getattr(torch_api, "reset_peak_memory_stats", None)
    peak_allocated = getattr(torch_api, "max_memory_allocated", None)
    reserved = getattr(torch_api, "memory_reserved", None)
    peak_reserved = getattr(torch_api, "max_memory_reserved", None)
    stack: list[patch] = []
    try:
        activity = torch.profiler.ProfilerActivity
        activities = [activity.CPU]
        if device.type != "cpu":
            gpu_activity = getattr(activity, device.type.upper())
            if gpu_activity not in torch.profiler.supported_activities():
                raise RuntimeError(f"Torch profiler has no {device.type} activity support")
            activities.append(gpu_activity)
        payload = json.dumps({"prompt": args.prompt, "max_tokens": args.tokens, "greedy": True}).encode("utf-8")
        sync()
        warmup_rows = []
        for _ in range(args.warmup):
            warm_status, warm_body, warm_wall = exchange(payload)
            try:
                warm_response = json.loads(warm_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                warm_response = {}
            warmup_rows.append({
                "http_status": warm_status, "roundtrip_s": warm_wall,
                "response_bytes": len(warm_body),
                "tokens_generated": (warm_response.get("metrics") or {}).get("tokens_generated")
                if isinstance(warm_response, dict) else None,
            })
            if warm_status != 200:
                raise RuntimeError(f"warmup HTTP request returned status {warm_status}")
        baseline_rows = []
        for _ in range(args.baseline_runs):
            baseline_status, baseline_body, baseline_wall = exchange(payload)
            try:
                baseline_response = json.loads(baseline_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                baseline_response = {}
            baseline_rows.append({
                "http_status": baseline_status, "roundtrip_s": baseline_wall,
                "response_bytes": len(baseline_body),
                "response_text": baseline_response.get("text")
                if isinstance(baseline_response, dict) else None,
                "request_tokens_per_s": (
                    float((baseline_response.get("metrics") or {}).get("tokens_generated", 0)) / baseline_wall
                    if isinstance(baseline_response, dict) and baseline_wall > 0 else 0.0
                ),
                "engine_metrics": _engine_metric_summary(
                    baseline_response.get("metrics") if isinstance(baseline_response, dict) else None
                ),
            })
            if baseline_status != 200:
                raise RuntimeError(f"baseline HTTP request returned status {baseline_status}")
        CTX.stats = ServerStats()
        if callable(allocated):
            state.allocator_before = int(allocated(device))
        if callable(reset_peak):
            reset_peak(device)
        _patched_service_spans(stack)

        class CapturingHandler(InferenceHandler):
            def do_POST(self) -> None:
                _thread_state.profile = state
                original_reader = self.rfile
                self.rfile = TimedReader(original_reader, state)
                begin, cpu_begin = time.perf_counter(), time.process_time()
                try:
                    with annotate_engine(deep=True), torch.profiler.profile(
                        activities=activities, record_shapes=True,
                    ) as profiler:
                        state.torch_profile = profiler
                        with torch.profiler.record_function("rwkv_ssd::request"):
                            state.cprofile.enable()
                            request_begin, request_cpu_begin = time.perf_counter(), time.process_time()
                            try:
                                super().do_POST()
                            finally:
                                state.cprofile.disable()
                                state.wall_s = time.perf_counter() - request_begin
                                state.process_cpu_s = time.process_time() - request_cpu_begin
                        sync()
                    state.trace_finalization_s = max(0.0, time.perf_counter() - begin - state.wall_s)
                    # Some Windows Arc Torch builds bind Kineto's device
                    # callbacks to the recording thread. Analyze before the
                    # HTTP handler thread exits instead of exporting events
                    # from the benchmark's main thread.
                    analysis_started = time.perf_counter()
                    try:
                        state.torch_summary, state.torch_timeline = profile_device(
                            profiler, device.type, bool(args.timeline), deep=True,
                        )
                    except Exception as exc:
                        state.torch_analysis_error = f"{type(exc).__name__}: {exc}"
                    state.trace_analysis_s = time.perf_counter() - analysis_started
                except BaseException as exc:
                    state.failure = f"{type(exc).__name__}: {exc}"
                    raise
                finally:
                    if state.wall_s == 0.0:
                        state.wall_s = time.perf_counter() - begin
                        state.process_cpu_s = time.process_time() - cpu_begin
                    self.rfile = original_reader
                    _thread_state.profile = None

        # Replace the server's handler class before the next accepted request.
        server.RequestHandlerClass = CapturingHandler
        sync()
        before_disk = None
        disk_ctx = disk_snapshot(args.physical_disk)
        with disk_ctx as disk_reader:
            if disk_reader:
                before_disk = disk_reader()
            status, response_body, client_wall_s = exchange(payload)
            sync()
            after_disk = disk_reader() if disk_reader else None
        try:
            decoded = json.loads(response_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            decoded = {"unparsed_response": response_body[:1000].decode("utf-8", errors="replace")}
        measured_exclusive_ms = sum(float(row["exclusive_ms"]) for row in state.rows.values())
        state.rows["http.handler_unattributed"] = {
            "calls": 1,
            "inclusive_ms": max(0.0, state.wall_s * 1000.0 - measured_exclusive_ms),
            "exclusive_ms": max(0.0, state.wall_s * 1000.0 - measured_exclusive_ms),
        }
        report.update({
            "effective_device": str(device), "device_name": torch_api.get_device_name(device) if device.type != "cpu" else None,
            "warmup_requests": warmup_rows,
            "unprofiled_baseline_requests": baseline_rows,
            "unprofiled_baseline_median_roundtrip_s": statistics.median(
                float(row["roundtrip_s"]) for row in baseline_rows
            ),
            "torch_cpu_threads": torch.get_num_threads(),
            "torch_cpu_interop_threads": torch.get_num_interop_threads(),
            "http_status": status, "response_bytes": len(response_body),
            "response_text": decoded.get("text") if isinstance(decoded, dict) else None,
            "output_matches_all_unprofiled_baselines": all(
                row.get("response_text") == (decoded.get("text") if isinstance(decoded, dict) else None)
                for row in baseline_rows
            ),
            "tokens_generated": (decoded.get("metrics") or {}).get("tokens_generated", 0)
            if isinstance(decoded, dict) else 0,
            "prompt_tokens": (decoded.get("metrics") or {}).get("prompt_tokens", 0)
            if isinstance(decoded, dict) else 0,
            "handler_wall_s": state.wall_s, "http_roundtrip_with_profiler_s": client_wall_s,
            "torch_trace_finalization_s": state.trace_finalization_s,
            "torch_trace_analysis_s": state.trace_analysis_s,
            "output_process_cpu_s": state.process_cpu_s,
            "service_spans": [
                {"stage": name, **values}
                for name, values in sorted(state.rows.items(), key=lambda row: -float(row[1]["inclusive_ms"]))
            ],
            "python_hotspots": _python_rows(state.cprofile),
            "torch_profile": state.torch_summary,
            "torch_profile_analysis_error": state.torch_analysis_error,
            "timeline_events": len(state.torch_timeline),
            "engine_metrics": _engine_metric_summary(
                decoded.get("metrics") if isinstance(decoded, dict) else None
            ),
            "unprofiled_baseline_median_request_tokens_per_s": statistics.median(
                float(row["request_tokens_per_s"]) for row in baseline_rows
            ),
            "device_memory": {
                "allocated_before_bytes": state.allocator_before,
                "allocated_after_bytes": int(allocated(device)) if callable(allocated) else None,
                "peak_allocated_bytes": int(peak_allocated(device)) if callable(peak_allocated) else None,
                "reserved_after_bytes": int(reserved(device)) if callable(reserved) else None,
                "peak_reserved_bytes": int(peak_reserved(device)) if callable(peak_reserved) else None,
            },
            "server_stats": CTX.stats.snapshot() if CTX.stats is not None else None,
            "error": state.failure,
        })
        if before_disk is not None and after_disk is not None:
            report["physical_disk_delta"] = {key: after_disk[key] - before_disk[key] for key in after_disk}
        if status != 200:
            raise RuntimeError(f"local HTTP probe returned status {status}: {decoded}")
    finally:
        for item in reversed(stack):
            item.stop()
        server.server_close()
        if CTX.scheduler is not None:
            CTX.scheduler.close()
        engine.close()
        CTX.engine = None
        CTX.scheduler = None
        CTX.stats = None

    write(args.report, report)
    if args.timeline:
        write(args.timeline, {"traceEvents": state.torch_timeline})
    print(f"Report: {args.report}", flush=True)


if __name__ == "__main__":
    main()
