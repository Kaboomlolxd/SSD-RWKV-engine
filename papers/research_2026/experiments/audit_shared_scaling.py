"""Audit the saved shared-scaling timing and provider-counter records."""
from __future__ import annotations

import hashlib
import argparse
import json
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_EVIDENCE = ROOT / "papers/research_2026/evidence/2026-11-25-shared-scaling"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE)
    args = parser.parse_args()
    evidence = args.evidence_dir.resolve()
    timing = json.loads((evidence / "results.json").read_text(encoding="utf-8"))
    counters = json.loads((evidence / "counters.json").read_text(encoding="utf-8"))
    counter_by_size = {row["batch_size"]: row for row in counters["raw"]}
    checks: list[dict[str, object]] = []
    for summary in timing["summary"]:
        size = int(summary["batch_size"])
        counter = counter_by_size[size]
        timing_rows = [row for row in timing["raw"] if row["batch_size"] == size]
        exact_texts = all(
            row["exact_text_parity"]
            and row["texts"] == counter["texts"]
            for row in timing_rows
        )
        expected_counts = [4] * size
        token_counts = (
            counter["independent_per_session_tokens"]
            == expected_counts
            and counter["shared_per_session_tokens"] == expected_counts
        )
        independent_bytes = int(counter["independent_metrics"]["streamed_bytes"])
        shared_bytes = int(counter["shared_metrics"]["streamed_bytes"])
        checks.append({
            "batch_size": size,
            "timing_pairs": len(timing_rows),
            "all_timing_pairs_exact_text_parity": all(row["exact_text_parity"] for row in timing_rows),
            "counter_replay_text_matches_each_timing_replicate": exact_texts,
            "exact_four_generated_tokens_per_session_both_modes": token_counts,
            "independent_logical_provider_bytes": independent_bytes,
            "shared_logical_provider_bytes": shared_bytes,
            "logical_provider_byte_reduction_fraction": 1 - shared_bytes / independent_bytes,
            "speedup_replicates": [float(row["speedup_ratio"]) for row in timing_rows],
            "speedup_median_recomputed": statistics.median(float(row["speedup_ratio"]) for row in timing_rows),
        })
    source_files = [
        "papers/research_2026/experiments/shared_scaling.py",
        "papers/research_2026/experiments/audit_shared_scaling.py",
        "tests/chatrwkv_greedy.py",
        "rwkv_ssd/runtime/engine.py",
        "rwkv_ssd/runtime/weight_provider.py",
        "rwkv_ssd/backends/chatrwkv.py",
        "rwkv_ssd/backends/rwkv7_batch.py",
    ]
    if (evidence / "protocol.json").is_relative_to(ROOT):
        source_files.append(str((evidence / "protocol.json").relative_to(ROOT)))
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True
    ).stdout.strip()
    audit = {
        "schema_version": 1,
        "git_head": revision,
        "source_sha256": {name: digest(ROOT / name) for name in source_files},
        "input_hashes_match": timing["inputs"] == counters["inputs"],
        "all_checks_pass": (
            timing["inputs"] == counters["inputs"]
            and all(
                row["all_timing_pairs_exact_text_parity"]
                and row["counter_replay_text_matches_each_timing_replicate"]
                and row["exact_four_generated_tokens_per_session_both_modes"]
                for row in checks
            )
        ),
        "checks": checks,
        "interpretation": (
            "The counter replay is an independent run, not an extra timing replicate. "
            "Logical provider bytes are not physical device reads. The bootstrap "
            "intervals in results.json use four paired timing replicates only."
        ),
    }
    out = evidence / "audit.json"
    out.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
