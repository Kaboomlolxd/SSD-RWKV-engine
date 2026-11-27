"""Confirm a pack-bound native plan runs while its source FP16 file is absent."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[3]
PACK = ROOT / "test_model/runtime_pack_2.9b_grouped_quality"
FULL = ROOT / "test_model/rwkv7-g1g-2.9b-20260526-ctx8192-FP16.bin"
PLAN = ROOT / "papers/research_2026/evidence/2026-11-25-native-plan/rwkv7-g1g-2.9b.plan"
REFERENCE = ROOT / "papers/research_2026/evidence/2026-11-25-native-plan/parity.json"
OUTPUT = ROOT / "papers/research_2026/evidence/2026-11-25-native-plan/absent_checkpoint.json"
PROMPT = "Write a short explanation of why recurrent models can be useful for local applications."


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    if not FULL.is_file() or not PLAN.is_file():
        raise FileNotFoundError("source native checkpoint or plan is missing")
    backup = FULL.with_name(FULL.name + ".temporarily-unavailable")
    if backup.exists():
        raise FileExistsError(backup)
    os.replace(FULL, backup)
    result: dict = {"source_checkpoint_absent_during_engine_load": not FULL.exists()}
    try:
        for key in list(os.environ):
            if key.startswith("RWKV") or key in {"OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"}:
                os.environ.pop(key, None)
        os.environ.update({
            "RWKV_CPU_THREADS": "4", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
            "RWKV_PROMOTE_FULL_Z": "0", "RWKVCPP_NATIVE_U8": "1",
            "RWKVCPP_NATIVE_U8_PACKED_ONLY": "1", "RWKVCPP_LAYER_CACHE_BYTES": "0",
        })
        from rwkv_ssd.runtime.config import EngineConfig
        from rwkv_ssd.runtime.engine import InferenceEngine
        engine = InferenceEngine(EngineConfig(
            pack_dir=PACK, mode="streaming", backend="rwkvcpp", device="cpu",
            checkpoint_path=str(PLAN), max_tokens=4, greedy=True,
            cache_format="none", decode_disk_cache="0", prefetch_enabled=False,
        ))
        started = time.perf_counter()
        engine.load()
        load_seconds = time.perf_counter() - started
        try:
            tokens = engine.generate_tokens(PROMPT)
            logits = engine.backend.probe_logits()
            state = engine.backend._state
            result.update({
                "load_seconds": load_seconds,
                "token_ids": tokens,
                "logits_sha256": hashlib.sha256(logits.tobytes()).hexdigest(),
                "state_sha256": hashlib.sha256(state.tobytes()).hexdigest(),
                "native_layer_streaming": engine.backend._native_layer_streaming_active(),
                "plan_bytes": PLAN.stat().st_size,
                "pack_weights_bytes": (PACK / "weights.bin").stat().st_size,
            })
        finally:
            engine.close()
    finally:
        os.replace(backup, FULL)
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    full_reference = next(row for row in reference["conditions"] if row["condition"] == "full_checkpoint")
    for key in ("token_ids", "logits_sha256", "state_sha256"):
        if result[key] != full_reference[key]:
            raise AssertionError(f"absent-file result differs from reference: {key}")
    if FULL.exists() is False:
        raise AssertionError("source checkpoint was not restored")
    result.update({
        "output_parity_with_full_checkpoint": True,
        "scope": "One Windows host and one RWKV-7 G1G pack. The source FP16 file was temporarily renamed only for this engine invocation and restored by finally.",
    })
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
