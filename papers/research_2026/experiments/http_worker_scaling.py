"""Measure real local HTTP worker-pool behavior with concurrent requests."""
from __future__ import annotations

import concurrent.futures
import hashlib
import http.client
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if os.name != "nt":
    raise SystemExit("This frozen study runner is specific to the Windows host.")

PACK = ROOT / "test_model/runtime_pack"
CHECKPOINT = ROOT / "test_model/rwkv7-g1d-0.1b-20260129-ctx8192.pth"
PROMPTS = [
    "Hello. Reply in one short sentence.",
    "Explain why a recurrent model keeps state between tokens.",
    "Give one practical use for a small language model.",
    "Describe a careful scientific measurement in plain language.",
    "What tradeoff does lower memory use create for inference speed?",
    "Write a concise note about a rainy afternoon.",
    "Name one way to make a software experiment reproducible.",
    "Why might a server process several independent requests together?",
]
WORKER_COUNTS = (1, 2, 4)
CONCURRENCIES = (1, 2, 4, 8)
REPLICATES = 3
MAX_TOKENS = 4


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def request_json(url: str, *, method: str = "GET", payload: dict[str, Any] | None = None, timeout: float = 300.0) -> dict[str, Any]:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method=method,
        headers={"Content-Type": "application/json"} if body is not None else {},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')}") from exc


def wait_ready(
    base: str,
    workers: int,
    proc: subprocess.Popen[bytes],
    timeout_s: float = 240.0,
) -> tuple[float, dict[str, Any]]:
    started = time.perf_counter()
    deadline = started + timeout_s
    last: Any = None
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode} before healthy: {last}")
        try:
            health = request_json(base + "/health", timeout=2.0)
            pool = health.get("workers", {})
            if (
                health.get("ready")
                and int(pool.get("healthy_workers", 0)) == workers
                and not pool.get("degraded", False)
            ):
                return time.perf_counter() - started, health
            last = health
        except (OSError, ValueError, RuntimeError, http.client.HTTPException) as exc:
            last = str(exc)
        time.sleep(0.5)
    raise TimeoutError(f"server failed to reach {workers} healthy workers: {last}")


def public_health(raw: dict[str, Any]) -> dict[str, Any]:
    result = dict(raw)
    result.pop("pack", None)
    return result


def post_completion(base: str, prompt: str, barrier: threading.Barrier) -> dict[str, Any]:
    barrier.wait(timeout=30.0)
    started = time.perf_counter()
    payload = {
        "model": "rwkv-ssd-local",
        "prompt": prompt,
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "greedy": True,
        "stream": False,
    }
    body = request_json(
        base + "/v1/completions", method="POST", payload=payload, timeout=300.0
    )
    elapsed = time.perf_counter() - started
    metrics = body.get("rwkv_ssd_metrics", {})
    queue_wait_s = metrics.get("queue_wait_s")
    return {
        "prompt": prompt,
        "text": body["choices"][0]["text"],
        "completion_tokens": int(body.get("usage", {}).get("completion_tokens", 0)),
        "client_latency_s": elapsed,
        "server_queue_wait_ms": None if queue_wait_s is None else float(queue_wait_s) * 1000.0,
        "server_total_wall_s": metrics.get("total_wall_s"),
        "worker_rss_peak_bytes": metrics.get("process_rss_peak_bytes"),
    }


def wave(base: str, prompts: list[str]) -> dict[str, Any]:
    barrier = threading.Barrier(len(prompts))
    submitted = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        futures = [pool.submit(post_completion, base, prompt, barrier) for prompt in prompts]
        responses = [future.result() for future in futures]
    wall = time.perf_counter() - submitted
    return {"wall_s": wall, "responses": responses}


def cleanup(proc: subprocess.Popen[bytes]) -> None:
    # This PID is the exact server process spawned by this study; /T closes only
    # its worker descendants. Wait for the tree and use the process handle as a
    # final fallback if taskkill is unavailable.
    try:
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired):
        if proc.poll() is None:
            proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def percentile(values: list[float], q: float) -> float:
    return float(np_quantile(values, q))


def np_quantile(values: list[float], q: float) -> float:
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    position = (len(values) - 1) * q
    low = math.floor(position)
    high = math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def main() -> None:
    evidence = ROOT / "papers/research_2026/evidence/2026-11-25-http-workers"
    evidence.mkdir(parents=True, exist_ok=True)
    python = Path(sys.executable)
    env = os.environ.copy()
    port_base = 18361
    all_raw: list[dict[str, Any]] = []
    worker_summaries: list[dict[str, Any]] = []
    canonical: dict[str, str] = {}
    all_server_metrics: dict[str, Any] = {}

    def save_partial() -> None:
        partial = {
            "schema_version": 1,
            "status": "running",
            "protocol": "papers/research_2026/evidence/2026-11-25-http-workers/protocol.json",
            "raw_waves_completed": len(all_raw),
            "workers_completed": worker_summaries,
            "raw_waves": all_raw,
            "single_worker_reference_outputs": canonical,
        }
        (evidence / "results.partial.json").write_text(
            json.dumps(partial, indent=2) + "\n", encoding="utf-8"
        )

    def parse_server_metrics(payload: str) -> dict[str, float]:
        wanted = {
            "rwkv_ssd_requests_total",
            "rwkv_ssd_requests_failed",
            "rwkv_ssd_requests_rejected",
            "rwkv_ssd_tokens_generated_total",
            "rwkv_ssd_queue_wait_ms_p50",
            "rwkv_ssd_queue_wait_ms_p95",
            "rwkv_ssd_ttft_ms_p50",
            "rwkv_ssd_ttft_ms_p95",
            "rwkv_ssd_generation_ms_p50",
            "rwkv_ssd_generation_ms_p95",
        }
        parsed: dict[str, float] = {}
        for line in payload.splitlines():
            fields = line.split()
            if len(fields) == 2 and fields[0] in wanted:
                try:
                    parsed[fields[0]] = float(fields[1])
                except ValueError:
                    continue
        return parsed
    for worker_count in WORKER_COUNTS:
        port = port_base + worker_count
        base = f"http://127.0.0.1:{port}"
        log_path = evidence / f"server-workers-{worker_count}.log"
        log_file = log_path.open("wb")
        command = [
            str(python), "-m", "app.serve",
            "--host", "127.0.0.1",
            "--port", str(port),
            "--model", str(PACK),
            "--checkpoint", str(CHECKPOINT),
            "--backend", "chatrwkv",
            "--mode", "streaming",
            "--workers", str(worker_count),
            "--max-queue", "16",
            "--request-timeout", "300",
            "--max-tokens", str(MAX_TOKENS),
            "--greedy",
        ]
        started = time.perf_counter()
        proc = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        try:
            startup_s, initial_health = wait_ready(base, worker_count, proc)
            initial_health = public_health(initial_health)
            # Exercise every worker before recording waves. With no session_id,
            # requests are independent and do not transfer recurrent state.
            warm_prompts = PROMPTS[:worker_count]
            warm = wave(base, warm_prompts)
            rows: list[dict[str, Any]] = []
            for concurrency in CONCURRENCIES:
                prompts = PROMPTS[:concurrency]
                for replicate in range(REPLICATES):
                    ordered = prompts if replicate % 2 == 0 else list(reversed(prompts))
                    result = wave(base, ordered)
                    for response in result["responses"]:
                        if worker_count == 1:
                            canonical.setdefault(response["prompt"], response["text"])
                        else:
                            reference = canonical.get(response["prompt"])
                            if reference is None:
                                # Worker=1 is run first, including the eight
                                # request wave, so every tested prompt has a ref.
                                raise RuntimeError("missing single-worker output reference")
                            response["exact_text_match_single_worker"] = response["text"] == reference
                    rows.append({
                        "worker_count": worker_count,
                        "concurrency": concurrency,
                        "replicate": replicate,
                        "wall_s": result["wall_s"],
                        "responses": result["responses"],
                    })
                    all_raw.append(rows[-1])
                    save_partial()
            final_health = public_health(request_json(base + "/health"))
            with urllib.request.urlopen(base + "/metrics", timeout=10.0) as response:
                server_metrics = parse_server_metrics(
                    response.read().decode("utf-8", errors="replace")
                )
            all_server_metrics[str(worker_count)] = server_metrics
            latencies = [
                float(response["client_latency_s"])
                for row in rows
                for response in row["responses"]
            ]
            queue_values = [
                float(response["server_queue_wait_ms"])
                for row in rows
                for response in row["responses"]
                if response["server_queue_wait_ms"] is not None
            ]
            summaries = []
            for concurrency in CONCURRENCIES:
                group = [row for row in rows if row["concurrency"] == concurrency]
                wave_times = [float(row["wall_s"]) for row in group]
                token_counts = [
                    sum(int(resp["completion_tokens"]) for resp in row["responses"])
                    for row in group
                ]
                summaries.append({
                    "concurrency": concurrency,
                    "replicates": len(group),
                    "wave_wall_s": wave_times,
                    "wave_wall_s_median": statistics.median(wave_times),
                    "aggregate_generated_tokens_per_wave": token_counts,
                    "aggregate_tok_s_median": statistics.median(
                        count / elapsed for count, elapsed in zip(token_counts, wave_times)
                    ),
                    "per_request_client_latency_s_p50": percentile(
                        [float(resp["client_latency_s"]) for row in group for resp in row["responses"]], 0.5
                    ),
                    "per_request_client_latency_s_p95": percentile(
                        [float(resp["client_latency_s"]) for row in group for resp in row["responses"]], 0.95
                    ),
                    "exact_text_parity": all(
                        bool(resp.get("exact_text_match_single_worker", True))
                        for row in group for resp in row["responses"]
                    ),
                })
            worker_summaries.append({
                "workers": worker_count,
                "port": port,
                "startup_to_healthy_s": startup_s,
                "warmup_wave_s": warm["wall_s"],
                "initial_health": initial_health,
                "final_health": final_health,
                "request_latency_p50_s": percentile(latencies, 0.5),
                "request_latency_p95_s": percentile(latencies, 0.95),
                "queue_wait_p50_ms": server_metrics.get("rwkv_ssd_queue_wait_ms_p50"),
                "queue_wait_p95_ms": server_metrics.get("rwkv_ssd_queue_wait_ms_p95"),
                "concurrency": summaries,
            })
        finally:
            cleanup(proc)
            log_file.close()

    record = {
        "schema_version": 1,
        "protocol": "papers/research_2026/evidence/2026-11-25-http-workers/protocol.json",
        "host": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "python": sys.version,
        },
        "inputs": {
            "checkpoint_sha256": sha256(CHECKPOINT),
            "pack_weights_sha256": sha256(PACK / "weights.bin"),
            "manifest_sha256": sha256(PACK / "manifest.json"),
            "checkpoint_bytes": CHECKPOINT.stat().st_size,
            "pack_weight_bytes": (PACK / "weights.bin").stat().st_size,
        },
        "settings": {
            "backend": "chatrwkv",
            "mode": "streaming",
            "workers": list(WORKER_COUNTS),
            "concurrency": list(CONCURRENCIES),
            "replicates": REPLICATES,
            "max_tokens": MAX_TOKENS,
            "warm_host_file_cache": True,
            "thread_overrides": {
                key: env.get(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "RWKV_CPU_THREADS")
            },
        },
        "workers": worker_summaries,
        "raw_waves": all_raw,
        "metrics_endpoint": all_server_metrics,
        "single_worker_reference_outputs": canonical,
    }
    out = evidence / "results.json"
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    (evidence / "results.partial.json").unlink(missing_ok=True)
    print(json.dumps({"output": str(out), "workers": [
        {"workers": row["workers"], "startup_s": row["startup_to_healthy_s"], "concurrency": row["concurrency"]}
        for row in worker_summaries
    ]}, indent=2))


if __name__ == "__main__":
    main()
