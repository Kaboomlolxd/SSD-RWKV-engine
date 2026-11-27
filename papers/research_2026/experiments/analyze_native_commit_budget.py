"""Audit native commit-budget outcomes and emit a compact comparison."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / "papers/research_2026/evidence/2026-11-25-native-commit-budget"
GIB = 1024 ** 3


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def analyze(folder):
    protocol = read(folder / "protocol.json")
    rows = []
    for cap in protocol["caps_bytes"]:
        for name in protocol["conditions"]:
            path = folder / f"{cap}-{name}.json"
            trial = read(path)
            require(trial["configuration"] == name and trial["limit_bytes"] == cap, path.name)
            require(trial["job_peak_commit_bytes"] > 0 and trial["process_peak_commit_bytes"] > 0,
                    f"Invalid peaks: {path.name}")
            events = trial["events"]
            completed = [e for e in events if e["event"] == "request_done"]
            starts = [e for e in events if e["event"] == "request_start"]
            require([e["index"] for e in starts] == list(range(len(starts))), path.name)
            require([e["index"] for e in completed] == list(range(len(completed))), path.name)
            messages = [msg["code"] for msg in trial["job_messages"]]
            require(6 in messages or 7 in messages or 8 in messages,
                    f"No worker assignment/exit evidence: {path.name}")
            require(trial["complete"] == (trial["returncode"] == 0 and bool(events)
                    and events[-1]["event"] == "trace_done"), path.name)
            if trial["complete"]:
                require(len(starts) == len(completed) == len(protocol["rows"]), path.name)
                require(10 not in messages and trial["job_peak_commit_bytes"] <= cap,
                        f"Completed trace with an ambiguous commit limit: {path.name}")
            for start, end in zip(starts, completed):
                require(len(end["token_ids"]) == protocol["max_tokens"], path.name)
                require(end["packed_head_active"] == protocol["conditions"][name]["packed_head"], path.name)
                scheduled = protocol["rows"][end["index"]][0]
                require(scheduled <= start["issued_s"] <= scheduled + .25, f"arrival drift: {path.name}")
                require(0 <= end["queue_s"] <= end["first_token_s"] <= end["latency_s"], path.name)
                require(abs(end["latency_s"] - end["queue_s"] - end["service_s"]) < 1e-6, path.name)
                require(end["provider_bytes"] >= 0, path.name)
            timings = [e["latency_s"] for e in completed]
            tokens = [e["token_ids"] for e in completed]
            finish = completed[-1]["finish_s"] if completed else None
            loads = [e["seconds"] for e in events if e["event"] == "loaded"]
            log_path = path.with_suffix(".log")
            rows.append({
                "configuration": name, "cap_gib": cap / GIB, "complete": trial["complete"],
                "windows_job_memory_limit_message": 10 in messages,
                "last_stage": events[-1]["event"] if events else None,
                "exit_code": trial["returncode"], "job_peak_commit_gib": trial["job_peak_commit_bytes"] / GIB,
                "reported_job_peak_exceeds_cap": trial["job_peak_commit_bytes"] > cap,
                "max_observed_working_set_gib": max((e["memory"]["peak_rss"] / GIB
                    for e in events if "memory" in e), default=None),
                "startup_s": loads[0] if loads else None,
                "client_latency_s": timings, "queue_s": [e["queue_s"] for e in completed],
                "service_s": [e["service_s"] for e in completed],
                "output_ids": tokens, "tokens_per_trace_second": len(tokens) * protocol["max_tokens"] / finish
                    if trial["complete"] else None,
                "raw_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "log_sha256": hashlib.sha256(log_path.read_bytes()).hexdigest(),
            })
    pair_checks = []
    for cap in [x / GIB for x in protocol["caps_bytes"]]:
        a, b = [row for row in rows if row["cap_gib"] == cap and row["configuration"].startswith("stream_")]
        if a["complete"] and b["complete"]:
            pairs = zip(a["output_ids"], b["output_ids"], strict=True)
            pair_checks.append({"cap_gib": cap, "identical_output_ids_by_request": [x == y for x, y in pairs]})
    across_caps = {}
    for name in protocol["conditions"]:
        matched = [row["output_ids"] for row in rows if row["configuration"] == name and row["complete"]]
        across_caps[name] = (all(r == matched[0] for r in matched) if len(matched) > 1 else None)
    return {"scope": "one fixed trace per cell; successful-only latencies; no p95 or physical RAM claim",
            "protocol_sha256": hashlib.sha256((folder / "protocol.json").read_bytes()).hexdigest(),
            "rows": rows, "stream_head_token_parity": pair_checks, "same_config_output_parity_across_caps": across_caps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DEFAULT)
    args = parser.parse_args()
    result = analyze(args.folder)
    with (args.folder / "analysis.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    for r in result["rows"]:
        print(r["cap_gib"], r["configuration"], r["complete"], r["windows_job_memory_limit_message"],
              round(r["job_peak_commit_gib"], 3), [round(t, 2) for t in r["client_latency_s"]])


if __name__ == "__main__":
    main()
