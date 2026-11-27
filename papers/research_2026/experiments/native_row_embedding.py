"""Matched dense versus row embedding study under Windows Job commit limits."""
from __future__ import annotations

import argparse
import ctypes as ct
from ctypes import wintypes as w
import hashlib
import json
import os
from pathlib import Path
import platform
import queue
import statistics
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "papers/research_2026/evidence/2026-11-25-native-row-embedding"
BASE = ROOT / "test_model/rwkv7-g1g-2.9b-20260526-ctx8192"
PACK = ROOT / "test_model/runtime_pack_2.9b_grouped_quality"
PLAN = ROOT / "papers/research_2026/evidence/2026-11-25-native-plan/rwkv7-g1g-2.9b.plan"
LIB = ROOT / "tmp/native-commit-build/bin/librwkv.dll"
CONFIGS = {"dense": (PLAN, "streaming", True), "rows": (PLAN, "streaming", True)}
GIB = 1024 ** 3
LOW, HIGH = 7 * GIB // 2, 5 * GIB
CELLS = ((LOW, "dense"), (LOW, "rows"), (HIGH, "rows"), (HIGH, "dense"),
         (LOW, "rows"), (LOW, "dense"), (HIGH, "dense"), (HIGH, "rows"))
ROWS = [
    (0, "Write a short explanation of why recurrent models can be useful for local applications."),
    (2, "Describe a practical way to make a scientific result easier to reproduce."),
    (4, "List two factors that affect response time when several people share a computer."),
]
TOKENS = 12
ENV = {
    "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
    "RWKV_CPU_THREADS": "4", "RWKVCPP_NATIVE_U8": "auto", "RWKVCPP_NATIVE_U8_PACKED_ONLY": "auto",
    "RWKVCPP_LAYER_CACHE_BYTES": "0", "RWKV_PROMOTE_FULL_Z": "0", "RWKVCPP_GPU_LAYERS": "0",
    "RWKV_WARM_DISK_CACHE": "0", "RWKV_DECODE_DISK_CACHE": "0", "RWKV_STREAM_LAYER_CACHE": "0",
}


class BasicLimits(ct.Structure):
    _fields_ = [
        ("process_time", ct.c_int64), ("job_time", ct.c_int64), ("flags", w.DWORD),
        ("min_working_set", ct.c_size_t), ("max_working_set", ct.c_size_t),
        ("active_process_limit", w.DWORD), ("affinity", ct.c_size_t),
        ("priority_class", w.DWORD), ("scheduling_class", w.DWORD),
    ]


class IO(ct.Structure):
    _fields_ = [(name, ct.c_uint64) for name in ("reads", "writes", "others", "read", "write", "other")]


class Limits(ct.Structure):
    _fields_ = [
        ("basic", BasicLimits), ("io", IO), ("process_limit", ct.c_size_t),
        ("job_limit", ct.c_size_t), ("peak_process", ct.c_size_t), ("peak_job", ct.c_size_t),
    ]


class Port(ct.Structure):
    _fields_ = [("key", ct.c_void_p), ("port", w.HANDLE)]


def win_api():
    dll = ct.WinDLL("kernel32", use_last_error=True)
    for name, args, result in (
        ("CreateJobObjectW", (ct.c_void_p, w.LPCWSTR), w.HANDLE),
        ("SetInformationJobObject", (w.HANDLE, ct.c_int, ct.c_void_p, w.DWORD), w.BOOL),
        ("QueryInformationJobObject", (w.HANDLE, ct.c_int, ct.c_void_p, w.DWORD, ct.c_void_p), w.BOOL),
        ("AssignProcessToJobObject", (w.HANDLE, w.HANDLE), w.BOOL),
        ("CloseHandle", (w.HANDLE,), w.BOOL),
        ("CreateIoCompletionPort", (w.HANDLE, w.HANDLE, ct.c_size_t, w.DWORD), w.HANDLE),
        ("GetQueuedCompletionStatus", (w.HANDLE, ct.POINTER(w.DWORD), ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_void_p), w.DWORD), w.BOOL),
        ("IsProcessInJob", (w.HANDLE, w.HANDLE, ct.POINTER(w.BOOL)), w.BOOL),
        ("GetCurrentProcess", (), w.HANDLE),
        ("SetErrorMode", (w.UINT,), w.UINT),
    ):
        f = getattr(dll, name)
        f.argtypes, f.restype = args, result
    return dll


def checked(value):
    if not value:
        raise ct.WinError(ct.get_last_error())
    return value


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, record):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")


def prepare(folder):
    folder.mkdir(parents=True, exist_ok=False)
    source_files = [Path(__file__), LIB, PLAN,
                    *(ROOT / name for name in ("rwkv_ssd/runtime/engine.py",
                     "rwkv_ssd/backends/rwkvcpp.py", "rwkv_ssd/runtime/native_plan.py",
                     "rwkv_ssd/runtime/packed_embedding.py", "rwkv_ssd/runtime/pack_codec.py",
                     "rwkv_ssd/runtime/weight_provider.py", "rwkv_ssd/runtime/weight_store.py",
                     "papers/research_2026/experiments/practical_deployment.py")),
                    PACK / "manifest.json", PACK / "meta.json", PACK / "weights.bin",
                    PACK / "quality_certificate.json"]
    protocol = {
        "question": "Does grouped-U8 embedding row lookup lower native private commit while preserving request outputs?",
        "identity": {p.relative_to(ROOT).as_posix(): {"bytes": p.stat().st_size, "sha256": sha(p)}
                     for p in source_files},
        "host": {"platform": platform.platform(), "processor": platform.processor(), "python": sys.version},
        "rows": ROWS, "max_tokens": TOKENS, "environment": ENV, "cells": CELLS,
        "method": "Identical packed-head native model, guarded DLL, single-file mmap pack and fixed FIFO trace. One environment flag changes embedding materialization. Two repetitions per cap and condition; reverse paired order. Fresh process under a Windows Job before loading. Uncontrolled OS cache. Output token, final logit and state digests checked after each completed request. Timings descriptive.",
        "outcome": "Completion and Job peak private commit. Capture per-request provider bytes, exact parity, process working set, error status and cap notifications. A private commit cap does not constrain mapped pages or report minimum physical RAM.",
    }
    write(folder / "protocol.json", protocol)


def child(name):
    if sys.stdin.readline() != "go\n":
        raise RuntimeError("Child was not released by the budget controller")
    api = win_api()
    api.SetErrorMode(0x0001 | 0x0002 | 0x8000)
    inset = w.BOOL()
    checked(api.IsProcessInJob(api.GetCurrentProcess(), None, ct.byref(inset)))
    if not inset.value:
        raise RuntimeError("Child not in a job")
    import faulthandler
    faulthandler.enable()
    from practical_deployment import memory
    from rwkv_ssd.runtime.config import EngineConfig
    from rwkv_ssd.runtime.engine import InferenceEngine

    def emit(event, **fields):
        print("BUDGET " + json.dumps({"event": event, **fields}), flush=True)

    path, mode, packed = CONFIGS[name]
    engine = InferenceEngine(EngineConfig(pack_dir=PACK, checkpoint_path=str(path), mode=mode,
        backend="rwkvcpp", device="cpu", strategy="cpu fp32", max_tokens=TOKENS,
        greedy=True, cache_format="none", decode_disk_cache="0", prefetch_enabled=False))
    timer = time.perf_counter
    t = timer()
    try:
        emit("loading", memory=memory())
        engine.load()
        if engine.backend._native_layer_streaming_active() != (mode == "streaming"):
            raise RuntimeError("unexpected execution mode")
        emit("loaded", seconds=timer() - t, memory=memory())
        backend = engine.backend
        load_global = backend._load_layer_global_weights
        def measured_load(*args, **kwargs):
            first = not backend._layer_global_weights
            if first:
                emit("before_globals", memory=memory())
            result = load_global(*args, **kwargs)
            if first:
                used = backend._layer_packed_embedding is not None
                emit("after_globals", memory=memory(), row_embedding_active=used)
                if used != (name == "rows"):
                    raise RuntimeError("wrong embedding implementation")
            return result
        backend._load_layer_global_weights = measured_load
        arrivals = queue.Queue()
        start = timer()

        def produce():
            for index, (planned, prompt) in enumerate(ROWS):
                time.sleep(max(0, start + planned - timer()))
                arrivals.put((index, prompt, timer() - start))

        producer = threading.Thread(target=produce, daemon=True)
        producer.start()
        for _ in ROWS:
            index, prompt, issued = arrivals.get()
            began = timer() - start
            boundaries = []
            emit("request_start", index=index, issued_s=issued, service_start_s=began)
            tokens = engine.generate_tokens(prompt, token_callback=lambda *_: boundaries.append(timer() - start))
            end = timer() - start
            head_active = engine.backend._layer_packed_head is not None
            if packed != head_active:
                raise RuntimeError("packed head request fell back to a different head path")
            if len(tokens) != TOKENS or len(boundaries) != len(tokens):
                raise RuntimeError("generation did not use the planned token allowance")
            emit("request_done", index=index, finish_s=end, queue_s=began - issued,
                 latency_s=end - issued, service_s=end - began, first_token_s=boundaries[0] - issued,
                 token_ids=tokens, memory=memory(), packed_head_active=head_active,
                 provider_bytes=engine.metrics.streamed_bytes,
                 logits_sha256=hashlib.sha256(backend._last_logits.tobytes()).hexdigest(),
                 state_sha256=hashlib.sha256(backend._state.tobytes()).hexdigest())
        emit("trace_done", seconds=end, memory=memory())
    finally:
        engine.close()


def run_cell(folder, name, limit, index):
    api = win_api()
    job = checked(api.CreateJobObjectW(None, None))
    port = None
    proc = None
    stem = folder / f"{index}-{limit}-{name}"
    started = time.perf_counter()
    try:
        info = Limits()
        info.basic.flags = 0x0200 | 0x2000  # JOB_MEMORY | KILL_ON_JOB_CLOSE
        info.job_limit = limit
        checked(api.SetInformationJobObject(job, 9, ct.byref(info), ct.sizeof(info)))
        port = checked(api.CreateIoCompletionPort(ct.c_void_p(-1), None, 0, 1))
        association = Port(1, port)
        checked(api.SetInformationJobObject(job, 7, ct.byref(association), ct.sizeof(association)))
        child_env = {k: v for k, v in os.environ.items() if not k.startswith("RWKV")}
        child_env.update(ENV, RWKVCPP_DLL=str(LIB), RWKVCPP_NATIVE_LAYER_PACKED_HEAD="1",
                         RWKVCPP_NATIVE_ROW_EMBEDDING=str(int(name == "rows")))
        with stem.with_suffix(".log").open("xb") as log:
            proc = subprocess.Popen([sys.executable, "-u", __file__, "child", name],
                                    stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                                    cwd=ROOT, env=child_env, creationflags=subprocess.CREATE_NO_WINDOW)
            checked(api.AssignProcessToJobObject(job, int(proc._handle)))
            inside = w.BOOL()
            checked(api.IsProcessInJob(int(proc._handle), job, ct.byref(inside)))
            if not inside.value:
                raise RuntimeError("Windows did not assign worker to the new limited job")
            try:
                proc.communicate(b"go\n", timeout=420)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                raise
        checked(api.QueryInformationJobObject(job, 9, ct.byref(info), ct.sizeof(info), None))
        messages = []
        while True:
            msg, key, pointer = w.DWORD(), ct.c_size_t(), ct.c_void_p()
            if not api.GetQueuedCompletionStatus(port, ct.byref(msg), ct.byref(key), ct.byref(pointer), 0):
                if ct.get_last_error() != 258:
                    raise ct.WinError(ct.get_last_error())
                break
            messages.append({"code": msg.value, "process_id": pointer.value})
        events = [json.loads(line[7:]) for line in stem.with_suffix(".log").read_text(
            encoding="utf-8", errors="replace").splitlines() if line.startswith("BUDGET ")]
        complete = proc.returncode == 0 and bool(events) and events[-1]["event"] == "trace_done"
        result = {"configuration": name, "limit_bytes": info.job_limit,
                  "job_peak_commit_bytes": info.peak_job, "process_peak_commit_bytes": info.peak_process,
                  "elapsed_with_startup_s": time.perf_counter() - started, "returncode": proc.returncode,
                  "job_messages": messages, "complete": complete, "events": events}
        write(stem.with_suffix(".json"), result)
        print(index, name, limit / GIB, complete, proc.returncode, info.peak_job / GIB, flush=True)
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
        api.CloseHandle(job)
        if port:
            api.CloseHandle(port)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "child"))
    parser.add_argument("name", nargs="?")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if sys.platform != "win32" or ct.sizeof(ct.c_void_p) != 8:
        raise RuntimeError("64-bit Windows required")
    if args.action == "prepare":
        prepare(args.out)
    elif args.action == "child":
        child(args.name)
    else:
        protocol = json.loads((args.out / "protocol.json").read_text(encoding="utf-8"))
        for rel, spec in protocol["identity"].items():
            path = ROOT / rel
            if path.stat().st_size != spec["bytes"] or sha(path) != spec["sha256"]:
                raise RuntimeError(f"Study identity changed: {rel}")
        if [list(cell) for cell in CELLS] != protocol["cells"]:
            raise ValueError("cell order differs from the protocol")
        for index, (cap, name) in enumerate(CELLS):
            if not (args.out / f"{index}-{cap}-{name}.json").exists():
                run_cell(args.out, name, cap, index)


if __name__ == "__main__":
    main()
