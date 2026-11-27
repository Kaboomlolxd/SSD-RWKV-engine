"""Replay native memory-cap cells after the decoder and error-path changes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import native_commit_budget as base

ROOT = base.ROOT
OUT = ROOT / "papers/research_2026/evidence/2026-11-25-native-commit-replay"
CELLS = [
    (base.CAPS[0], "stream_dense_head"),
    (base.CAPS[0], "resident_fp16"),
    (base.CAPS[0], "stream_packed_head"),
    (base.CAPS[1], "stream_packed_head"),
    (base.CAPS[1], "stream_dense_head"),
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def codec_probe():
    import numpy as np
    from rwkv_ssd.runtime.pack_codec import _decode_grouped_u8_values

    # Match the exact earlier arithmetic, keeping the formerly allocated
    # float32 cast in a separate offline reference.
    rng = np.random.default_rng(20261125)
    outcomes = []
    for size, group in [(0, 32), (1, 32), (31, 32), (32, 32), (33, 32), (8192, 32),
                        (131073, 64), (262144, 128)]:
        q = rng.integers(0, 256, size=size, dtype=np.uint8)
        scales = rng.uniform(-40, 25, size=((size + group - 1) // group, 2)).astype(np.float32)
        scales.sort(axis=1)
        if len(scales) > 1:
            scales[1] = 0  # A constant-valued group.
        values = np.empty(size, dtype=np.float32)
        full, remainder = divmod(size, group)
        if full:
            old_q = q[:full * group].astype(np.float32).reshape(full, group)
            delta = (scales[:full, 1] - scales[:full, 0]) * (1.0 / 255.0)
            out = values[:full * group].reshape(full, group)
            np.multiply(old_q, delta[:, None], out=out)
            np.add(out, scales[:full, 0, None], out=out)
        if remainder:
            offset = full * group
            mn = scales[full, 0]
            delta = (scales[full, 1] - mn) * (1.0 / 255.0)
            values[offset:] = mn + q[offset:].astype(np.float32) * delta
        new = _decode_grouped_u8_values(q, scales, group)
        outcomes.append({"elements": size, "group": group, "byte_identical": new.tobytes() == values.tobytes()})
    if any(not row["byte_identical"] for row in outcomes):
        raise RuntimeError("grouped U8 decode differs from the baseline arithmetic")
    return {"numpy_version": np.__version__, "seed": 20261125, "cases": outcomes}


def prepare(folder, library):
    folder.mkdir(parents=True, exist_ok=True)
    protocol = base.OUT / "protocol.json"
    sources = [library, Path(__file__), Path(base.__file__), ROOT / "rwkv_ssd/runtime/pack_codec.py",
               ROOT / "backends/rwkvcpp_ref/rwkv.cpp", ROOT / "backends/rwkvcpp_ref/rwkv_model_loading.inc"]
    base.write(folder / "protocol.json", {
        "question": "Does reducing grouped U8 temporary allocations improve feasibility, and does a native buffer guard convert a load crash into an allocation error?",
        "cells": [{"limit_bytes": cap, "configuration": name} for cap, name in CELLS],
        "baseline_protocol_sha256": base.sha(protocol),
        "dll": str(library.relative_to(ROOT)), "identity": {str(p.relative_to(ROOT)): base.sha(p) for p in sources},
        "changes": ["grouped U8 decodes the UInt8 values into the destination buffer before the same Float32 multiply/add",
                    "native resident loader guards a failed allocation and releases the model on initializer failure"],
        "scope": "Fresh processes, same trace, one replay per cell, same host, uncontrolled cache state; use successes for feasibility and timing as descriptive.",
    })


def run(folder):
    protocol = read(folder / "protocol.json")
    base.LIB = ROOT / protocol["dll"]
    if base.sha(base.OUT / "protocol.json") != protocol["baseline_protocol_sha256"]:
        raise ValueError("baseline protocol changed")
    for name, digest in protocol["identity"].items():
        if base.sha(ROOT / name) != digest:
            raise ValueError(f"changed input: {name}")
    codec_out = folder / "codec_parity.json"
    if not codec_out.exists():
        base.write(codec_out, codec_probe())
    for cap, name in CELLS:
        if not (folder / f"{cap}-{name}.json").exists():
            base.run_cell(folder, name, cap)


def summarize(folder):
    records = []
    for cap, name in CELLS:
        p_before = base.OUT / f"{cap}-{name}.json"
        p_after = folder / p_before.name
        before, after = read(p_before), read(p_after)
        reference = before if before["complete"] else read(base.OUT / f"{base.CAPS[1]}-{name}.json")
        new_events = [e for e in after["events"] if e["event"] == "request_done"]
        a_ids = [e["token_ids"] for e in reference["events"] if e["event"] == "request_done"]
        b_ids = [e["token_ids"] for e in new_events]
        parity = a_ids == b_ids if after["complete"] and reference["complete"] else None
        if parity is False:
            raise RuntimeError(f"Matched output differs: {name}, {cap}")
        new_messages = [item["code"] for item in after["job_messages"]]
        if after["complete"] and (10 in new_messages or after["job_peak_commit_bytes"] > cap):
            raise RuntimeError(f"Ambiguous success: {name}, {cap}")
        old_log = p_before.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
        new_log = p_after.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
        records.append({"configuration": name, "cap_gib": cap / base.GIB,
                        "before_complete": before["complete"], "after_complete": after["complete"],
                        "after_job_memory_limit_message": 10 in new_messages,
                        "before_job_reported_peak_gib": before["job_peak_commit_bytes"] / base.GIB,
                        "after_job_reported_peak_gib": after["job_peak_commit_bytes"] / base.GIB,
                        "after_process_peak_working_set_gib": max((e["memory"]["peak_rss"] / base.GIB
                            for e in after["events"] if "memory" in e), default=None),
                        "reference_cap_gib_for_token_comparison": reference["limit_bytes"] / base.GIB,
                        "matched_token_ids": parity,
                        "client_latency_s": [e["latency_s"] for e in new_events],
                        "before_access_violation": "access violation" in old_log.lower(),
                        "after_access_violation": "access violation" in new_log.lower(),
                        "after_explicit_native_allocation_diagnostic": "Unable to allocate CPU model buffer" in new_log,
                        "raw_before_sha256": base.sha(p_before), "raw_after_sha256": base.sha(p_after)})
    base.write(folder / "analysis.json", {"records": records})
    print(json.dumps(records, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "summarize"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--library", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.out, args.library.resolve())
    elif args.action == "run":
        run(args.out)
    else:
        summarize(args.out)


if __name__ == "__main__":
    main()
