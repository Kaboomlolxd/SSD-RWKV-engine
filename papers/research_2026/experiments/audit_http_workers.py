"""Recompute completeness, parity, token accounting and RSS for HTTP study."""
from __future__ import annotations

import hashlib
import json
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "papers/research_2026/evidence/2026-11-25-http-workers"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    data = json.loads((EVIDENCE / "results.json").read_text(encoding="utf-8"))
    expected_requests = {"1": 46, "2": 47, "4": 49}
    expected_tokens = {"1": 184, "2": 188, "4": 196}
    prompt_refs = data["single_worker_reference_outputs"]
    waves = data["raw_waves"]
    checks: list[dict[str, object]] = []
    for row in data["workers"]:
        count = int(row["workers"])
        key = str(count)
        metrics = data["metrics_endpoint"][key]
        process_rows = row["final_health"]["workers"]["workers"]
        rss = [int(process["rss_bytes"]) for process in process_rows]
        raw_for_count = [wave for wave in waves if int(wave["worker_count"]) == count]
        request_rows = [
            response
            for wave in raw_for_count
            for response in wave["responses"]
        ]
        parity = all(
            response["text"] == prompt_refs.get(response["prompt"])
            and (count == 1 or response.get("exact_text_match_single_worker") is True)
            for response in request_rows
        )
        checks.append({
            "worker_count": count,
            "waves": len(raw_for_count),
            "requests_in_measured_waves": len(request_rows),
            "each_measured_request_reports_four_generated_tokens": all(
                int(response["completion_tokens"]) == 4 for response in request_rows
            ),
            "outputs_match_single_worker_reference": parity,
            "requests_total_including_warmup": int(metrics["rwkv_ssd_requests_total"]),
            "failed_requests": int(metrics["rwkv_ssd_requests_failed"]),
            "rejected_requests": int(metrics["rwkv_ssd_requests_rejected"]),
            "tokens_total_including_warmup": int(metrics["rwkv_ssd_tokens_generated_total"]),
            "expected_requests_total": expected_requests[key],
            "expected_tokens_total": expected_tokens[key],
            "worker_rss_bytes": rss,
            "worker_rss_median_bytes": int(statistics.median(rss)),
            "worker_rss_total_bytes": sum(rss),
            "manifest_memory_estimate_per_worker_bytes": int(
                row["final_health"]["workers"]["memory_estimate_bytes_per_worker"]
            ),
            "server_queue_wait_ms_p50": row.get("queue_wait_p50_ms"),
            "server_queue_wait_ms_p95": row.get("queue_wait_p95_ms"),
        })
    files = [
        "papers/research_2026/experiments/http_worker_scaling.py",
        "papers/research_2026/evidence/2026-11-25-http-workers/protocol.json",
        "app/serve.py",
        "app/worker_pool.py",
        "rwkv_ssd/runtime/engine.py",
        "rwkv_ssd/runtime/metrics.py",
        "rwkv_ssd/backends/chatrwkv.py",
    ]
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True
    ).stdout.strip()
    audit = {
        "schema_version": 1,
        "git_head": revision,
        "source_sha256_at_audit": {name: sha256(ROOT / name) for name in files},
        "all_checks_pass": (
            len(waves) == 36
            and all(row["waves"] == 12 for row in checks)
            and all(row["requests_in_measured_waves"] == 45 for row in checks)
            and all(row["each_measured_request_reports_four_generated_tokens"] for row in checks)
            and all(row["outputs_match_single_worker_reference"] for row in checks)
            and all(row["failed_requests"] == 0 and row["rejected_requests"] == 0 for row in checks)
            and all(
                row["requests_total_including_warmup"] == expected_requests[str(row["worker_count"])]
                and row["tokens_total_including_warmup"] == expected_tokens[str(row["worker_count"])]
                for row in checks
            )
            and all(all(value > 0 for value in row["worker_rss_bytes"]) for row in checks)
        ),
        "checks": checks,
        "pre_fix_pilot_excluded": "results-pre-token-metric-fix.json",
        "interpretation": "Saved records are a single-host, fixed-arrival-wave service study. Worker RSS and service queue percentiles are descriptive; they do not establish a cross-host service-level objective.",
    }
    out = EVIDENCE / "audit.json"
    out.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
