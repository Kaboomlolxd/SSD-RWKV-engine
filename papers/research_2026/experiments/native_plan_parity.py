"""Compare native layer-streaming outputs using a full checkpoint and its plan."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
PACK = ROOT / "test_model/runtime_pack_2.9b_grouped_quality"
FULL = ROOT / "test_model/rwkv7-g1g-2.9b-20260526-ctx8192-FP16.bin"
PLAN = ROOT / "papers/research_2026/evidence/2026-11-25-native-plan/rwkv7-g1g-2.9b.plan"
OUTPUT = ROOT / "papers/research_2026/evidence/2026-11-25-native-plan/parity.json"
PROMPT = "Write a short explanation of why recurrent models can be useful for local applications."


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def controlled_environment() -> None:
    for key in list(os.environ):
        if key.startswith("RWKV") or key in {"OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"}:
            os.environ.pop(key, None)
    os.environ.update({
        "RWKV_CPU_THREADS": "4", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
        "RWKV_PROMOTE_FULL_Z": "0", "RWKVCPP_NATIVE_U8": "1",
        "RWKVCPP_NATIVE_U8_PACKED_ONLY": "1", "RWKVCPP_LAYER_CACHE_BYTES": "0",
    })


def run(label: str, checkpoint: Path) -> dict:
    from rwkv_ssd.runtime.config import EngineConfig
    from rwkv_ssd.runtime.engine import InferenceEngine

    engine = InferenceEngine(EngineConfig(
        pack_dir=PACK, mode="streaming", backend="rwkvcpp", device="cpu",
        checkpoint_path=str(checkpoint), max_tokens=4, greedy=True,
        cache_format="none", decode_disk_cache="0", prefetch_enabled=False,
    ))
    started = time.perf_counter()
    engine.load()
    load_s = time.perf_counter() - started
    try:
        token_ids = engine.generate_tokens(PROMPT)
        logits = engine.backend.probe_logits()
        state = engine.backend._state
        metrics = engine.metrics.to_dict()
        record = {
            "condition": label,
            "plan_or_checkpoint_bytes": checkpoint.stat().st_size,
            "load_seconds": load_s,
            "token_ids": token_ids,
            "logits_sha256": hashlib.sha256(logits.tobytes()).hexdigest(),
            "state_shape": list(state.shape),
            "state_sha256": hashlib.sha256(state.tobytes()).hexdigest(),
            "native_layer_streaming": engine.backend._native_layer_streaming_active(),
            "reported_rss_peak_bytes": int(metrics.get("process_rss_peak_bytes", 0)),
            "streamed_provider_bytes": int(metrics.get("streamed_bytes", 0)),
        }
    finally:
        engine.close()
    return record


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUTPUT)
    output = cli.parse_args().output
    if output.exists():
        raise FileExistsError(output)
    if not all(path.is_file() for path in (PACK / "manifest.json", PACK / "weights.bin", FULL, PLAN)):
        raise FileNotFoundError("study pack, full checkpoint, or metadata plan missing")
    controlled_environment()
    from rwkv_ssd.runtime.native_plan import verify_native_plan_binding
    plan_summary = verify_native_plan_binding(PLAN, PACK)
    # Alternate the first condition by using plan first on this frozen run.
    rows = [run("metadata_plan", PLAN), run("full_checkpoint", FULL)]
    if any(not row["native_layer_streaming"] for row in rows):
        raise AssertionError("native layer-streaming was not active")
    for key in ("token_ids", "logits_sha256", "state_shape", "state_sha256"):
        if rows[0][key] != rows[1][key]:
            raise AssertionError(f"full-checkpoint and plan mismatch: {key}")
    result = {
        "schema_version": 1,
        "host": platform.platform(),
        "processor": platform.processor(),
        "python": sys.version,
        "checkpoint_sha256": digest(FULL),
        "pack_manifest_sha256": digest(PACK / "manifest.json"),
        "pack_weights_sha256": digest(PACK / "weights.bin"),
        "plan_summary": plan_summary,
        "prompt": PROMPT,
        "max_new_tokens": 4,
        "configuration": {"backend": "rwkvcpp", "mode": "streaming", "device": "cpu",
                           "threads": 4, "native_u8_packed_only": True,
                           "decode_cache": False, "native_layer_cache_bytes": 0},
        "conditions": rows,
        "exact_token_logit_and_state_parity": True,
        "scope": "One Windows CPU host, one 2.9B G1G pack and one four-token greedy completion. Startup times are descriptive. The plan is a pack-bound metadata substitute; no RAM, physical-I/O, cold-start, or cross-model claim is tested.",
    }
    with output.open("x", encoding="utf-8") as record:
        json.dump(result, record, indent=2)
        record.write("\n")
    print(json.dumps({"output": str(output), "plan_summary": plan_summary,
                      "conditions": [{k: row[k] for k in ("condition", "plan_or_checkpoint_bytes", "load_seconds", "logits_sha256", "state_sha256")}
                                    for row in rows]}, indent=2))


if __name__ == "__main__":
    main()
