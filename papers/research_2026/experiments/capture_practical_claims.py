"""Derive practical claim values from the saved, identity-checked records."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

ROOT = Path(__file__).resolve().parents[1]
PRACTICAL = ROOT / "evidence/2026-11-12-practical"


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def main(output):
    sources = {}
    def source(name):
        p = ROOT / name
        sources[name] = digest(p)
        return read(p)
    old = source("evidence/2026-10-30/summary.json")
    allocation = {}
    for size in ["small", "large"]:
        policies = {p["policy"]: p for p in old["quality"][size]["policies"]}
        a, b = policies["all_u8_g128"], policies["u8_g128_dense_norm"]
        allocation[size] = {"uniform_control_bytes": a["control_bytes"], "preserved_control_bytes": b["control_bytes"],
            "extra_bytes": b["control_bytes"] - a["control_bytes"],
            "relative_byte_increase": b["control_bytes"] / a["control_bytes"] - 1,
            "fraction_of_observed_penalty_removed": 1 - b["delta_vs_native"] / a["delta_vs_native"],
            "uniform_delta_nll": a["delta_vs_native"], "preserved_delta_nll": b["delta_vs_native"]}
    n = source("evidence/2026-11-12/normalization_analysis.json")
    p = {r["policy"]: r for r in n["policies"]}
    assert p["u8_dense_norm_biases"]["control_bytes"] == p["u8_dense_norm_weights"]["control_bytes"]
    component = {"equal_encoded_control_bytes": p["u8_dense_norm_biases"]["control_bytes"],
        "bias_minus_scale_mean_nll": p["u8_dense_norm_biases"]["mean_nll"] - p["u8_dense_norm_weights"]["mean_nll"],
        "extra_full_norm_bytes_vs_bias_only": p["u8_dense_norm"]["control_bytes"] - p["u8_dense_norm_biases"]["control_bytes"]}
    primary = source("evidence/2026-11-12-practical/analysis.json")
    pread = source("evidence/2026-11-12-practical-pread-timing/analysis.json")
    for folder, analysis in [("2026-11-12-practical", primary), ("2026-11-12-practical-pread-timing", pread)]:
        assert analysis["protocol_sha256"] == digest(ROOT / "evidence" / folder / "protocol.json")
        source("evidence/" + folder + "/protocol.json")
    shared = source("evidence/2026-10-30/systems.json")
    assert shared["complete"]
    batches = []
    for row in shared["rows"]:
        size, trials = row["sessions"], row["trials"]
        assert len(trials) == 5
        singleton = statistics.median(t["singleton_seconds"] for t in trials)
        together = statistics.median(t["shared_seconds"] for t in trials)
        logical = {mode: [sum(m["streamed_bytes"] for m in t["metrics"][mode]) for t in trials]
                   for mode in ["singleton", "shared"]}
        assert all(t["outputs"]["singleton"] == t["outputs"]["shared"] for t in trials)
        assert all(sum(m["tokens_generated"] for m in t["metrics"][mode]) == 16 * size
                   for t in trials for mode in ["singleton", "shared"])
        assert all(len(set(values)) == 1 for values in logical.values())
        batches.append({"sessions": size, "singleton_seconds": singleton, "shared_seconds": together,
            "completion_ratio": singleton / together,
            "output_tokens_per_wall_second_singleton": 16 * size / singleton,
            "output_tokens_per_wall_second_shared": 16 * size / together,
            "logical_provider_bytes_singleton": logical["singleton"][0], "logical_provider_bytes_shared": logical["shared"][0],
            "logical_provider_byte_reduction_fraction": 1 - logical["shared"][0] / logical["singleton"][0]})
    parity = source("evidence/2026-11-12-shared-parity/results.json")
    assert parity["complete"]
    assert parity["protocol_sha256"] == digest(ROOT / "evidence/2026-11-12-shared-parity/protocol.json")
    observed = [r for c in parity["comparisons"] for r in c["positions"]]
    assert len(observed) == parity["summary"]["positions"] == 112
    assert all(r["state_exact"] == (r["state_sha256_reference"] == r["state_sha256_shared"]) for r in observed)
    assert all(r["logits_exact"] == (r["logits_sha256_reference"] == r["logits_sha256_shared"]) for r in observed)
    assert all(r["state_exact"] for r in observed) == parity["summary"]["all_states_exact"]
    assert all(c["reference_tokens"] == c["shared_tokens"] for c in parity["comparisons"]) == parity["summary"]["all_tokens_exact"]
    continuation = source("evidence/2026-11-12-practical/supporting_recorded/state_continuation.json")
    continued = continuation["checks"] + continuation["parking"] + continuation["fresh_uninterrupted_checks"]
    exact = all(all(r[k] for k in ["tokens_exact", "final_logits_exact", "final_state_exact"]) for r in continued)
    result = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "runner_sha256": digest(Path(__file__)),
        "normalization_allocation": allocation, "equal_byte_components": component,
        "executed_pack_quality": primary["quality"], "active_weight_payload_bytes": primary["active_weight_payload_bytes"],
        "active_payload_reduction_fraction": primary["active_payload_reduction_fraction"],
        "primary_request_and_memory": primary["timing"], "pread_extension": pread,
        "shared_workloads": batches, "shared_correctness": parity["summary"],
        "recorded_exact_continuation": {"comparisons": len(continued), "all_tokens_logits_final_state_exact": exact},
        "source_sha256": sources,
        "claim_scope": "Operational observations for the recorded models and CPU host. Encoded control bytes, active payload, required files, process working set and provider bytes are separate quantities. No commercial return, whole-corpus quality, population equivalence, minimum device RAM or physical SSD result is inferred."}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print("Captured", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PRACTICAL / "practical_claims.json")
    main(parser.parse_args().output)
