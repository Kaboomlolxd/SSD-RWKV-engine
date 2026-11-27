"""Single-axis pread extension of the frozen compact-pack study.

Selected after inspecting the mmap quality run and early timing replicates.
Keep the parent study immutable. Use its runner, inputs and token windows,
change only EngineConfig.io_backend, and record the selection chronology.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[3]
PARENT = ROOT / "papers/research_2026/evidence/2026-11-12-practical"
OUT = ROOT / "papers/research_2026/evidence/2026-11-12-practical-pread"
RUNNER = ROOT / "papers/research_2026/experiments/practical_deployment.py"
spec = importlib.util.spec_from_file_location("practical_deployment", RUNNER)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


def prepare(out):
    protocol = base.read(PARENT / "protocol.json")
    protocol.update(
        status="Single-axis extension frozen after inspecting complete mmap quality and early parent timing replicates; before any pread candidate execution",
        supplement={"question": "Does the read interface change process working set, request time or the recorded target losses for the same g32 pack?",
                    "parent_protocol_sha256": base.digest(PARENT / "protocol.json"),
                    "parent_windows_sha256": base.digest(PARENT / "windows.json"),
                    "parent_g32_quality_sha256": base.digest(PARENT / "quality_g32_streaming.json"),
                    "extension_runner_sha256": base.digest(__file__),
                    "only_treatment_change": "EngineConfig.io_backend: mmap to pread",
                    "interpretation": "Process working-set attribution may change while system page cache remains. Do not infer lower system-wide memory demand or device traffic."},
        quality_order=["g32_streaming"], timing_order=[["g32_streaming"] for _ in range(3)])
    protocol["engine_config"]["io_backend"] = "pread"
    name = str(Path(__file__).relative_to(ROOT)).replace("\\", "/")
    protocol["identity"][name] = {"sha256": base.digest(__file__), "bytes": Path(__file__).stat().st_size}
    base.write_new(out / "protocol.json", protocol)
    base.write_new(out / "windows.json", base.read(PARENT / "windows.json"))
    print("Pread extension frozen with identical six windows", flush=True)


def analyze(out):
    protocol = base.validate_protocol(out)
    supplement = protocol["supplement"]
    if supplement["extension_runner_sha256"] != base.digest(__file__):
        raise ValueError("Extension runner changed")
    for name, key in [("protocol.json", "parent_protocol_sha256"),
                      ("windows.json", "parent_windows_sha256"),
                      ("quality_g32_streaming.json", "parent_g32_quality_sha256")]:
        if base.digest(PARENT / name) != supplement[key]:
            raise ValueError("Parent record changed")
    windows = base.read(out / "windows.json")
    if windows != base.read(PARENT / "windows.json"):
        raise ValueError("Different input windows")
    candidate = base.read(out / "quality_g32_streaming.json")
    reference = base.read(PARENT / "quality_g32_streaming.json")
    primary = base.read(PARENT / "analysis.json")
    if not candidate["complete"] or candidate["protocol_sha256"] != base.digest(out / "protocol.json") or candidate["windows_sha256"] != base.digest(out / "windows.json"):
        raise ValueError("Incomplete or mismatched candidate")
    rows = []
    for spec, a, b in zip(windows, candidate["windows"], reference["windows"], strict=True):
        key = (spec["dataset"], spec["window"])
        if (a["dataset"], a["window"]) != key or (b["dataset"], b["window"]) != key:
            raise ValueError("Window pairing failed")
        if [r["target"] for r in a["rows"]] != spec["tokens"][spec["context"]:]:
            raise ValueError("Target pairing failed")
        if abs(statistics.mean(r["nll"] for r in a["rows"]) - a["mean_nll"]) > 1e-12:
            raise ValueError("Mean mismatch")
        rows.extend(zip(a["rows"], b["rows"], strict=True))
    trials = [base.read(out / f"timing_{i}_g32_streaming.json") for i in range(3)]
    for i, trial in enumerate(trials):
        if not trial["complete"] or trial["protocol_sha256"] != base.digest(out / "protocol.json") or trial["replicate"] != i:
            raise ValueError("Timing record mismatch")
        if [r["request"] for r in trial["requests"]] != ["first", "warm"] or any(len(r["token_ids"]) != 16 for r in trial["requests"]):
            raise ValueError("Timing workload mismatch")
        if trial["baseline"]["rss"] <= 0 or not trial["rss_samples"]:
            raise ValueError("Missing RSS")
    stats = lambda values: {"median": statistics.median(values), "min": min(values), "max": max(values), "values": values}
    timing = {"load_seconds": stats([r["load_seconds"] for r in trials]),
              "first_wall_seconds": stats([r["requests"][0]["wall_seconds"] for r in trials]),
              "warm_wall_seconds": stats([r["requests"][1]["wall_seconds"] for r in trials]),
              "warm_tokens_per_second": stats([r["requests"][1]["tokens_per_wall_second"] for r in trials]),
              "peak_process_rss_bytes": stats([r["final_memory"]["peak_rss"] for r in trials]),
              "within_process_repeat_tokens_exact": all(r["requests"][0]["token_ids"] == r["requests"][1]["token_ids"] for r in trials)}
    old = primary["timing"]["g32_streaming"]
    result = {"protocol_sha256": base.digest(out / "protocol.json"), "targets": len(rows),
        "all_target_records_equal_to_mmap": all(a == b for a, b in rows),
        "max_abs_target_loss_difference_to_mmap": max(abs(a["nll"] - b["nll"]) for a, b in rows),
        "mean_nll": statistics.mean(a["nll"] for a, b in rows),
        "timing": timing,
        "median_peak_rss_reduction_vs_mmap": 1 - timing["peak_process_rss_bytes"]["median"] / old["peak_process_rss_bytes"]["median"],
        "repeat_request_median_ratio_pread_over_mmap": timing["warm_wall_seconds"]["median"] / old["warm_wall_seconds"]["median"],
        "scope": supplement["interpretation"], "analysis_environment": base.environment()}
    base.write_new(out / "analysis.json", result)
    base.write_new(out / "evidence_hashes.json", {p.name: base.digest(p) for p in sorted(out.glob("*.json")) if ".partial." not in p.name})
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "run", "analyze"])
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    base.controlled_env()
    if args.command == "prepare":
        prepare(args.output_dir)
    elif args.command == "run":
        base.run(args.output_dir)
    else:
        analyze(args.output_dir)
