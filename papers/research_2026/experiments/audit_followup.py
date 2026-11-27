"""Recompute the October follow-up from target records, without a model runtime.

The audit checks identities before pairing. It writes a new derived record and
never changes the measurements. Requires Python and NumPy only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SEED = 20261112


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def audit_quality(path, protocol_path):
    raw, protocol = read(path), read(protocol_path)
    size = "small" if "small" in path.stem else "large"
    check(raw["complete"], "Incomplete source record")
    check(raw["protocol_sha256"] == digest(protocol_path), "Protocol digest mismatch")
    check(all(raw["roundtrip"].values()), "Recorded dense round trip failed")
    key = lambda w: (w["dataset"], w["window"])
    specs = {key(w): w for w in raw["windows"]}
    check(len(specs) == len(raw["windows"]), "Duplicate input window")
    check(len(specs) == len(protocol["datasets"]) * protocol[size]["windows_per_source"], "Window count mismatch")
    for spec in specs.values():
        expected = hashlib.sha256(np.asarray(spec["tokens"], dtype="<i4").tobytes()).hexdigest()
        check(expected == spec["token_sha256"], "Input token hash mismatch")
        check(len(spec["tokens"]) == spec["context"] + spec["targets"], "Input token count mismatch")
    inventory = {r["name"]: r for r in raw["inventory"]}
    policies, rows = {}, []
    for policy in raw["results"]:
        windows = {key(w): w for w in policy["windows"]}
        check(len(windows) == len(policy["windows"]) and set(windows) == set(specs), "Window identity mismatch")
        for identity, w in windows.items():
            spec = specs[identity]
            check([r["target"] for r in w["rows"]] == spec["tokens"][spec["context"]:], "Target sequence mismatch")
            losses = [r["nll"] for r in w["rows"]]
            check(np.isfinite(losses).all(), "Non-finite loss")
            check(abs(statistics.mean(losses) - w["mean_nll"]) < 1e-12, "Window mean mismatch")
        check(abs(statistics.mean(w["mean_nll"] for w in windows.values()) - policy["mean_nll"]) < 1e-12, "Policy mean mismatch")
        check(len({r["name"] for r in policy["controls"]}) == len(inventory), "Control count mismatch")
        for control in policy["controls"]:
            tensor = inventory[control["name"]]
            group = 32 if "g32" in policy["policy"] else 128
            expected = 8 + tensor["elements"] + 8 * ((tensor["elements"] + group - 1) // group) if control["quantized"] else tensor["native_bytes"]
            check(expected == control["stored_bytes"], "Encoded control byte mismatch")
        check(sum(c["stored_bytes"] for c in policy["controls"]) == policy["control_bytes"], "Control byte total mismatch")
        check(policy["policy"] not in policies, "Duplicate policy")
        policies[policy["policy"]] = windows
        rows.append({"policy": policy["policy"], "mean_nll": policy["mean_nll"], "control_bytes": policy["control_bytes"]})
    check(list(policies) == protocol[size]["policies"], "Policy list mismatch")
    order = list(specs)
    sources = [r["name"] for r in protocol["datasets"]]
    pairs = [(p, "native") for p in policies if p != "native"]
    pairs.append(("u8_g128_dense_norm", "all_u8_g128"))
    if "norm_only_g128" in policies:
        pairs.append(("norm_only_g128", "all_u8_g128"))
    contrasts = []
    for candidate, reference in pairs:
        delta = np.array([policies[candidate][k]["mean_nll"] - policies[reference][k]["mean_nll"] for k in order])
        rng = np.random.default_rng(SEED)
        strata = [delta[[k[0] == source for k in order]] for source in sources]
        boot = np.stack([s[rng.integers(0, len(s), (5000, len(s)))].mean(axis=1) for s in strata]).mean(axis=0)
        contrasts.append({"candidate": candidate, "reference": reference, "mean_delta": float(delta.mean()),
            "source_stratified_bootstrap95": np.quantile(boot, [.025, .975]).tolist(),
            "by_source": {source: float(values.mean()) for source, values in zip(sources, strata)},
            "leave_one_source_out": {source: float(delta[[k[0] != source for k in order]].mean()) for source in sources},
            "negative_windows": int((delta < 0).sum())})
    return {"source_sha256": digest(path), "windows": len(specs),
            "targets_per_policy": sum(s["targets"] for s in specs.values()), "policies": rows, "contrasts": contrasts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", type=Path, default=ROOT / "papers/research_2026/evidence/2026-10-30")
    parser.add_argument("--output", type=Path, default=ROOT / "papers/research_2026/evidence/2026-11-12/followup_audit.json")
    args = parser.parse_args()
    summary = {"analysis_date": "2026-11-12", "seed": SEED, "numpy": np.__version__,
               "script_sha256": digest(Path(__file__)),
               "scope": "Reanalysis of recorded measurements; no new inference or physical I/O measurement", "quality": {}}
    for size in ["small", "large"]:
        summary["quality"][size] = audit_quality(args.evidence_root / ("quality_" + size + ".json"), args.evidence_root / "protocol.json")
    systems_path = args.evidence_root / "systems.json"
    raw, published = read(systems_path), read(args.evidence_root / "summary.json")
    check(raw["complete"], "Incomplete system records")
    summary["systems"] = []
    for source, reported in zip(raw["rows"], published["systems"], strict=True):
        check(source["sessions"] == reported["sessions"], "Session count mismatch")
        for trial in source["trials"]:
            check(trial["outputs"]["singleton"] == trial["outputs"]["shared"] and trial["text_exact"], "Recorded text equality mismatch")
        medians = {mode: statistics.median(t[mode + "_seconds"] for t in source["trials"]) for mode in ["singleton", "shared"]}
        byte_counts = {mode: int(statistics.median(sum(m["streamed_bytes"] for m in t["metrics"][mode]) for t in source["trials"])) for mode in medians}
        for mode in medians:
            check(abs(medians[mode] - reported[mode + "_median"]) < 1e-12, "Timing median mismatch")
            check(byte_counts[mode] == reported["provider_streamed_bytes"][mode], "Logical byte mismatch")
        summary["systems"].append({"sessions": source["sessions"], "paired_trials": len(source["trials"]),
            "completion_medians_seconds": medians, "ratio_of_medians": medians["singleton"] / medians["shared"],
            "provider_bytes": byte_counts, "provider_decimal_GB": {m: n / 1e9 for m, n in byte_counts.items()},
            "provider_binary_GiB": {m: n / 2**30 for m, n in byte_counts.items()}, "text_exact_all": True})
    summary["systems_sha256"] = digest(systems_path)
    summary["checks_passed"] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("Verified target identities, means, codec bytes, paired windows, timing medians and text equality.")
    print(args.output)


if __name__ == "__main__":
    main()
