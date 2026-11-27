"""Check saved deployment records and independently repeat their analyses.

No model, native library, network access or inference is required. NumPy is
needed by the frozen deployment analyzer. Always use a new output directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
PAPERS = ROOT / "papers/research_2026"
EVIDENCE = PAPERS / "evidence"
SCRIPTS = PAPERS / "experiments"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    primary = EVIDENCE / "2026-11-12-practical"
    pread = EVIDENCE / "2026-11-12-practical-pread-timing"
    checked_hashes = {}
    for folder in [primary, pread]:
        for name, expected in read(folder / "evidence_hashes.json").items():
            path = folder / name
            require(digest(path) == expected, f"Changed evidence: {path}")
            checked_hashes[str(path.relative_to(ROOT))] = expected

    protocol = read(primary / "protocol.json")
    for name, spec in protocol["identity"].items():
        path = ROOT / name
        if path.suffix in {".py", ".dll", ".json"}:
            require(path.stat().st_size == spec["bytes"], f"Changed size: {name}")
            require(digest(path) == spec["sha256"], f"Changed identity: {name}")
            checked_hashes[name] = spec["sha256"]

    parity_folder = EVIDENCE / "2026-11-12-shared-parity"
    parity_protocol = read(parity_folder / "protocol.json")
    require(digest(SCRIPTS / "shared_session_parity.py")
            == parity_protocol["runner_sha256"], "Shared-session runner changed")
    for name, expected in parity_protocol["inputs"].items():
        path = ROOT / name
        if path.suffix in {".py", ".dll", ".json"}:
            require(digest(path) == expected, f"Shared-session input changed: {name}")
            checked_hashes[name] = expected
    parity = read(parity_folder / "results.json")
    positions = [p for c in parity["comparisons"] for p in c["positions"]]
    require(len(positions) == 112, "Shared-session record has wrong size")
    require(all(p["reference_token"] == p["shared_token"] for p in positions),
            "Shared-session per-position token differs")
    require(max(p["logits_max_abs"] for p in positions)
            == parity["summary"]["maximum_logit_absolute_error"],
            "Shared-session absolute-error summary differs")
    require(max(p["logits_relative_l2"] for p in positions)
            == parity["summary"]["maximum_logit_relative_l2"],
            "Shared-session relative-error summary differs")
    require(all(p["logits_finite"] and p["logits_allclose_1e5"] for p in positions),
            "Shared-session saved tolerance or finite check failed")

    def invoke(script, args):
        log = out / (script.removesuffix(".py") + ".log")
        with log.open("x", encoding="utf-8") as stream:
            subprocess.run([sys.executable, str(SCRIPTS / script), *args],
                           cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                           check=True)

    for folder, script, names in [
        (primary, "practical_deployment.py",
         ["protocol.json", "windows.json"]
         + [f"quality_{c}.json" for c in protocol["configs"]]
         + [f"timing_{i}_{c}.json" for i in range(3) for c in protocol["configs"]]),
        (pread, "practical_pread_timing.py",
         ["protocol.json"] + [f"timing_{i}_g32_streaming.json" for i in range(3)]),
    ]:
        destination = out / folder.name
        destination.mkdir()
        for name in names:
            shutil.copy2(folder / name, destination / name)
        invoke(script, ["analyze", "--output-dir", str(destination)])
        old, new = read(folder / "analysis.json"), read(destination / "analysis.json")
        old.pop("analysis_environment")
        new.pop("analysis_environment")
        require(old == new, f"Reanalysis differs: {script}")

    claim_path = out / "practical_claims.json"
    invoke("capture_practical_claims.py", ["--output", str(claim_path)])
    old, new = read(primary / "practical_claims.json"), read(claim_path)
    old.pop("time_utc")
    new.pop("time_utc")
    require(old == new, "Derived practical claims differ")
    for name, expected in new["source_sha256"].items():
        require(digest(PAPERS / name) == expected, f"Changed claim source: {name}")

    require(new["recorded_exact_continuation"] == {
        "comparisons": 30, "all_tokens_logits_final_state_exact": True},
        "Continuation evidence differs")
    require(new["shared_correctness"]["positions"] == 112,
            "Wrong shared-session position count")
    require(new["shared_correctness"]["all_states_exact"]
            and new["shared_correctness"]["all_tokens_exact"],
            "Shared-session state or token discrepancy")
    require(new["pread_extension"]["quality_diagnostic"]["targets"] == 64
            and new["pread_extension"]["quality_diagnostic"]["all_target_records_equal_to_mmap"],
            "Pread diagnostic differs")
    require(all(r["targets"] == 384 for r in new["executed_pack_quality"].values()),
            "Wrong primary target count")
    require((PAPERS / "main_technical_report.md").read_bytes()
            == (PAPERS / "sources/main_technical_report.md").read_bytes(),
            "Generated report mirror differs")

    report = {
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runner_sha256": digest(Path(__file__)),
        "result": "passed",
        "checks": [
            "Every saved primary and pread evidence-manifest digest agrees",
            "Frozen engine Python sources, native binding, DLL and metadata agree",
            "Primary analysis reproduced exactly apart from analysis environment",
            "Pread analysis reproduced exactly apart from analysis environment",
            "Practical claim capture reproduced exactly apart from capture time",
            "Every derived claim source hash agrees",
            "Primary quality scope is 384 targets per configuration",
            "Pread diagnostic scope is 64 matching targets",
            "Shared-session evidence has 112 exact state and token positions",
            "Shared-session logit-error maxima reproduce the per-position record",
            "Thirty recorded continuations have exact tokens, logits and final states",
            "Generated report Markdown mirror equals source",
        ],
        "checked_source_sha256": checked_hashes,
        "scope": "Saved-record validation and reanalysis. No new native experiment, clean-machine reproduction or independent quality sample.",
    }
    with (out / "saved_record_audit.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Saved-record audit passed: {out / 'saved_record_audit.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    main(parser.parse_args().output_dir.resolve())
