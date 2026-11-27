"""Finish the exploratory pread comparison with complete request traces.

The original quality extension was stopped after its first complete window.
Preserve that record and freeze this timing protocol before running requests.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[3]
PARENT = ROOT / "papers/research_2026/evidence/2026-11-12-practical"
DIAGNOSTIC = ROOT / "papers/research_2026/evidence/2026-11-12-practical-pread"
OUT = ROOT / "papers/research_2026/evidence/2026-11-12-practical-pread-timing"
spec = importlib.util.spec_from_file_location("deployment", ROOT / "papers/research_2026/experiments/practical_deployment.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


def prepare(out):
    old = base.read(DIAGNOSTIC / "protocol.json")
    protocol = {key: old[key] for key in ["configs", "pack", "identity", "engine_config", "timing", "environment", "resident_harness"]}
    protocol.update(status="Exploratory timing protocol frozen after stopping the slow 384-target pread run; before any pread timing replicate",
        question="What request-time and process-working-set cost does pread give for the same g32 pack?",
        quality_order=[], timing_order=[["g32_streaming"] for _ in range(3)],
        selection_history={"parent_protocol_sha256": base.digest(PARENT / "protocol.json"),
            "original_extension_protocol_sha256": base.digest(DIAGNOSTIC / "protocol.json"),
            "original_extension_partial_sha256": base.digest(DIAGNOSTIC / "quality_g32_streaming.partial.json"),
            "deviation_sha256": base.digest(DIAGNOSTIC / "deviation.json"),
            "timing_wrapper_sha256": base.digest(__file__),
            "quality_scope": "Use only the first completed window of 64 targets as a numerical read-interface diagnostic. Do not impute the other 320 targets. The full 384-target result belongs to the parent mmap configuration.",
            "only_configuration_change_from_parent": "io_backend=mmap to pread; implementation consequently copies transient provider buffers instead of borrowing stable mapped payloads."})
    name = str(Path(__file__).relative_to(ROOT)).replace("\\", "/")
    protocol["identity"][name] = {"sha256": base.digest(__file__), "bytes": Path(__file__).stat().st_size}
    base.write_new(out / "protocol.json", protocol)
    print("Pread request-timing protocol frozen", flush=True)


def analyze(out):
    protocol = base.validate_protocol(out)
    history = protocol["selection_history"]
    for path, field in [(PARENT / "protocol.json", "parent_protocol_sha256"),
                        (DIAGNOSTIC / "protocol.json", "original_extension_protocol_sha256"),
                        (DIAGNOSTIC / "quality_g32_streaming.partial.json", "original_extension_partial_sha256"),
                        (DIAGNOSTIC / "deviation.json", "deviation_sha256"),
                        (Path(__file__), "timing_wrapper_sha256")]:
        if base.digest(path) != history[field]:
            raise ValueError("Source identity changed: " + str(path))
    partial = base.read(DIAGNOSTIC / "quality_g32_streaming.partial.json")
    assert not partial["complete"] and len(partial["windows"]) == 1
    window = partial["windows"][0]
    reference = next(w for w in base.read(PARENT / "quality_g32_streaming.json")["windows"]
                     if (w["dataset"], w["window"]) == (window["dataset"], window["window"]))
    spec = next(w for w in base.read(PARENT / "windows.json")
                if (w["dataset"], w["window"]) == (window["dataset"], window["window"]))
    assert [r["target"] for r in window["rows"]] == spec["tokens"][spec["context"]:]
    assert len(window["rows"]) == 64
    assert abs(statistics.mean(r["nll"] for r in window["rows"]) - window["mean_nll"]) < 1e-12
    primary = base.read(PARENT / "analysis.json")
    trials = [base.read(out / f"timing_{i}_g32_streaming.json") for i in range(3)]
    for i, trial in enumerate(trials):
        assert trial["complete"] and trial["replicate"] == i and trial["config"] == "g32_streaming"
        assert trial["protocol_sha256"] == base.digest(out / "protocol.json")
        assert [r["request"] for r in trial["requests"]] == ["first", "warm"]
        assert all(len(r["token_ids"]) == 16 for r in trial["requests"])
        assert trial["baseline"]["rss"] > 0 and trial["rss_samples"]
        assert trial["plan"]["native_layer_streaming"]
    stats = lambda values: {"median": statistics.median(values), "min": min(values), "max": max(values), "values": values}
    timing = {"load_seconds": stats([r["load_seconds"] for r in trials]),
        "first_wall_seconds": stats([r["requests"][0]["wall_seconds"] for r in trials]),
        "warm_wall_seconds": stats([r["requests"][1]["wall_seconds"] for r in trials]),
        "warm_tokens_per_second": stats([r["requests"][1]["tokens_per_wall_second"] for r in trials]),
        "peak_process_rss_bytes": stats([r["final_memory"]["peak_rss"] for r in trials]),
        "peak_commit_bytes": stats([r["final_memory"]["peak_commit"] for r in trials]),
        "within_process_repeat_tokens_exact": all(r["requests"][0]["token_ids"] == r["requests"][1]["token_ids"] for r in trials)}
    old = primary["timing"]["g32_streaming"]
    result = {"protocol_sha256": base.digest(out / "protocol.json"),
        "quality_diagnostic": {"complete_windows": 1, "targets": 64,
            "all_target_records_equal_to_mmap": window["rows"] == reference["rows"],
            "max_abs_target_loss_difference_to_mmap": max(abs(a["nll"] - b["nll"]) for a, b in zip(window["rows"], reference["rows"], strict=True)),
            "mean_nll": window["mean_nll"], "quality_window_seconds_pread": window["elapsed_seconds"],
            "quality_window_seconds_mmap": reference["elapsed_seconds"]},
        "timing": timing,
        "median_peak_rss_reduction_vs_mmap": 1 - timing["peak_process_rss_bytes"]["median"] / old["peak_process_rss_bytes"]["median"],
        "repeat_request_median_ratio_pread_over_mmap": timing["warm_wall_seconds"]["median"] / old["warm_wall_seconds"]["median"],
        "scope": "Consecutive exploratory cohorts, not interleaved I/O treatments. Process working-set reduction does not measure system-wide page cache, minimum device RAM or physical traffic. Quality evidence for pread is one completed 64-target window.",
        "analysis_environment": base.environment()}
    base.write_new(out / "analysis.json", result)
    base.write_new(out / "evidence_hashes.json", {p.name: base.digest(p) for p in sorted(out.glob("*.json"))})
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["prepare", "run", "analyze"])
    p.add_argument("--output-dir", type=Path, default=OUT)
    args = p.parse_args()
    base.controlled_env()
    if args.command == "prepare":
        prepare(args.output_dir)
    elif args.command == "run":
        base.run(args.output_dir)
    else:
        analyze(args.output_dir)
