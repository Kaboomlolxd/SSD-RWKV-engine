"""Opt-in storage trace below provider metrics; no export of model data."""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import wraps
import math
import threading
import time
from unittest.mock import patch


def capture_io(engine, run, manifest):
    """Classify actual store API calls, including the prefill rows metrics clear."""
    from rwkv_ssd.backends import rwkv7_forward as forward

    stages = threading.local()
    events = []
    failures = Counter()
    cap = 16_384
    omitted = 0
    owner = threading.get_ident()
    origin = time.perf_counter_ns()

    def phase(fn, name):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            previous = getattr(stages, "name", None)
            stages.name = name
            try:
                return fn(*args, **kwargs)
            finally:
                stages.name = previous
        return wrapped

    def observe(fn, method):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            nonlocal omitted
            depth = getattr(stages, "store_depth", 0)
            if depth:
                return fn(*args, **kwargs)
            stages.store_depth = depth + 1
            started = time.perf_counter_ns()
            cpu_started = time.thread_time_ns()
            try:
                result = fn(*args, **kwargs)
            except BaseException as error:
                failures[(method, type(error).__name__)] += 1
                raise
            finally:
                stages.store_depth = depth
            cpu_ms = (time.thread_time_ns() - cpu_started) / 1e6
            end = time.perf_counter_ns()
            # Capture positional APIs used by the provider; classify other
            # calls separately rather than inventing a payload length.
            offset = None
            if method == "read_range" and len(args) >= 3:
                offset, size = args[0].offset + args[1], args[2]
            elif method == "read_span_into" and len(args) >= 2:
                offset, size = args[0], len(args[1])
            elif method == "read_bytes" and args:
                offset, size = args[0].offset, len(result)
            elif method in SPANS and len(args) >= 2:
                offset, size = args[0], len(result)
            else:
                size = len(result) if isinstance(result, (bytes, bytearray, memoryview)) else None
            if len(events) < cap:
                events.append((getattr(stages, "name", None) or (
                    "request_other" if threading.get_ident() == owner else "worker"
                ), method, offset, size, cpu_ms, started, end))
            else:
                omitted += 1
            return result
        return wrapped

    with ExitStack() as stack:
        for attr, label in (("_prefill_streaming_tokens", "prefill"),
                            ("forward_one_streaming", "token_forward")):
            stack.enter_context(patch.object(forward, attr, phase(getattr(forward, attr), label)))
        for method in (*SPANS, "read_bytes", "read_range", "read_bytes_for_shard", "read_bytes_many"):
            fn = getattr(engine.store, method, None)
            if callable(fn):
                stack.enter_context(patch.object(engine.store, method, observe(fn, method)))
        result = run()

    grouped = defaultdict(list)
    for event in events:
        grouped[event[:2]].append(event)
    groups = []
    for (stage, method), rows in sorted(grouped.items()):
        latencies = sorted((b - a) / 1e6 for *_, a, b in rows)
        sizes = [row[3] for row in rows if row[3] is not None]
        groups.append({"stage": stage, "method": method, "calls": len(rows),
                       "known_bytes": sum(sizes), "unknown_size_calls": len(rows) - len(sizes),
                       "calling_thread_cpu_ms": sum(row[4] for row in rows),
                       "sum_ms": sum(latencies), "p50_ms": latencies[math.ceil(len(rows) * .5) - 1],
                       "p95_ms": latencies[math.ceil(len(rows) * .95) - 1], "max_ms": latencies[-1]})

    # Offsets from separate shards are not comparable to a single file.
    spans = Counter((offset, size) for _, method, offset, size, *_ in events
                    if offset is not None and size is not None and method in SPANS)
    longest = sorted(events, key=lambda row: row[-2] - row[-1])[:24]
    return {
        "ids": result["ids"], "wall_s": result["wall_s"],
        "groups": groups, "recorded_calls": len(events), "omitted_calls": omitted,
        "provider_logical_bytes": result["logical_provider_bytes"],
        "physical_disk_delta": result.get("physical_disk_delta"),
        "repeat_span_bytes": (sum(size * (n - 1) for (_, size), n in spans.items())
                              if not manifest.is_sharded() else None),
        "failures": [{"method": m, "exception": e, "calls": n} for (m, e), n in failures.items()],
        "slowest": [{"stage": stage, "method": method, "offset": offset, "bytes": size,
                     "calling_thread_cpu_ms": cpu_ms,
                     "start_ms": (a - origin) / 1e6, "duration_ms": (b - a) / 1e6}
                    for stage, method, offset, size, cpu_ms, a, b in longest],
    }


SPANS = ("read_bytearray_span", "read_bytes_span", "read_memoryview_span", "read_span_into")
