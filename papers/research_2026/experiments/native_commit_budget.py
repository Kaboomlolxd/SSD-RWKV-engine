"""Fresh-process RWKV-7 deployment comparison under Windows Job commit limits."""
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
OUT = ROOT / "papers/research_2026/evidence/2026-11-25-native-commit-budget"
BASE = ROOT / "test_model/rwkv7-g1g-2.9b-20260526-ctx8192"
PACK = ROOT / "test_model/runtime_pack_2.9b_grouped_quality"
PLAN = ROOT / "papers/research_2026/evidence/2026-11-25-native-plan/rwkv7-g1g-2.9b.plan"
LIB = ROOT / "backends/rwkvcpp_ref/build/bin/librwkv.dll"
CONFIGS = {
    "resident_fp16": (BASE.with_name(BASE.name + "-FP16.bin"), "resident", False),
    "resident_q4k": (BASE.with_name(BASE.name + "-Q4_K.bin"), "resident", False),
    "stream_dense_head": (PLAN, "streaming", False),
    "stream_packed_head": (PLAN, "streaming", True),
}
GIB = 1024 ** 3
CAPS = (7 * GIB // 2, 5 * GIB, 9 * GIB)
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
    folder.mkdir(parents=True, exist_ok=True)
    source_files = [Path(__file__), LIB, ROOT / "rwkv_ssd/runtime/engine.py",
                    ROOT / "rwkv_ssd/backends/rwkvcpp.py", ROOT / "rwkv_ssd/runtime/native_plan.py",
                    PACK / "manifest.json", PACK / "meta.json", PACK / "weights.bin",
                    PACK / "quality_certificate.json", *(row[0] for row in CONFIGS.values())]
    paths = dict.fromkeys(source_files)
    protocol = {
        "question": "Which native CPU early deployment configurations complete a fixed staggered request trace under enforced process-tree private commit caps?",
        "exploratory_after": "Earlier unbounded 2.9B measurement of process private commit informed cap selection; no Job-limited run inspected at freeze.",
        "identity": {str(p.relative_to(ROOT)): {"bytes": p.stat().st_size, "sha256": sha(p)} for p in paths},
        "host": {"platform": platform.platform(), "processor": platform.processor(), "python": sys.version},
        "caps_bytes": CAPS, "rows": ROWS, "max_tokens": TOKENS, "threads": 4,
        "schedule": "Fresh 64-bit workers join distinct Windows Jobs before importing the engine; FIFO single lane; one passage through all cells, varying position across caps. Two streaming variants change only the head representation. The resident paths use different native representations.",
        "order": [[2, 0, 3, 1], [1, 3, 0, 2], [0, 2, 1, 3]],
        "conditions": {name: {"native_input": str(path.relative_to(ROOT)), "mode": mode, "packed_head": packed}
                       for name, (path, mode, packed) in CONFIGS.items()},
        "analysis": "Report successful trace completion, job peak commit, process peak working set, startup, each issue-to-completion and service time, aggregate tokens per trace wall time, and ordered token IDs. Primary is cap feasibility. Three arrivals give no stable p95 estimate. Errors retain phase and exit code; code alone does not diagnose a cap refusal. No total device memory or throughput SLO claim.",
        "limitations": "File pages, OS cache, and RAM of the parent are outside the job commit budget; OS cache state is uncontrolled; one host. Trace measures in-process FIFO service, not HTTP or layer sharing.",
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
                 provider_bytes=engine.metrics.streamed_bytes)
        emit("trace_done", seconds=end, memory=memory())
    finally:
        engine.close()


def run_cell(folder, name, limit):
    api = win_api()
    job = checked(api.CreateJobObjectW(None, None))
    port = None
    proc = None
    stem = folder / f"{limit}-{name}"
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
        child_env.update(ENV, RWKVCPP_DLL=str(LIB), RWKVCPP_NATIVE_LAYER_PACKED_HEAD=str(int(CONFIGS[name][2])))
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
        print(name, limit / GIB, complete, proc.returncode, info.peak_job / GIB, flush=True)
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
        for cap, order in zip(CAPS, protocol["order"], strict=True):
            for idx in order:
                name = list(CONFIGS)[idx]
                if not (args.out / f"{cap}-{name}.json").exists():
                    run_cell(args.out, name, cap)


if __name__ == "__main__":
    main()
