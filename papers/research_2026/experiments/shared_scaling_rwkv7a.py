"""Exploratory shared-generation scaling on the RWKV-7a deep-embedding variant."""
from __future__ import annotations

import hashlib
import json
import platform
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from papers.research_2026.experiments.shared_scaling import generation

PACK = ROOT / "test_model/runtime_pack_rwkv7a_v1"
CHECKPOINT = ROOT / "test_model/rwkv7a-g1d-0.1b-20260212-ctx8192.pth"
OUT_DIR = ROOT / "papers/research_2026/evidence/2026-11-25-shared-scaling-rwkv7a"
PROMPTS = [
    "Hello. Reply in one short sentence.",
    "Explain why a recurrent model keeps state between tokens.",
    "Give one practical use for a small language model.",
    "Describe a careful scientific measurement in plain language.",
]
SIZES = (1, 2, 4)
REPLICATES = 2
MAX_TOKENS = 4


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if not (PACK / "manifest.json").is_file() or not CHECKPOINT.is_file():
        raise FileNotFoundError("RWKV-7a pack or checkpoint is missing")
    protocol_path = OUT_DIR / "protocol.json"
    results_path = OUT_DIR / "results.json"
    if not protocol_path.is_file() or results_path.exists():
        raise FileExistsError("freeze protocol first; results are never overwritten")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol["identity"]["runner_sha256"] != sha256(Path(__file__)):
        raise ValueError("runner changed after protocol freeze")
    raw: list[dict] = []
    summaries: list[dict] = []
    for size in SIZES:
        prompts = PROMPTS[:size]
        warm_i = generation("independent", prompts, pack=PACK, checkpoint=CHECKPOINT)
        warm_b = generation("shared", prompts, pack=PACK, checkpoint=CHECKPOINT)
        if warm_i["texts"] != warm_b["texts"]:
            raise RuntimeError(f"warmup parity failed for batch {size}")
        pairs = []
        for rep in range(REPLICATES):
            order = ("independent", "shared") if rep % 2 == 0 else ("shared", "independent")
            modes = {}
            for mode in order:
                modes[mode] = generation(mode, prompts, pack=PACK, checkpoint=CHECKPOINT)
            independent, shared = modes["independent"], modes["shared"]
            if independent["texts"] != shared["texts"]:
                raise RuntimeError(f"measured parity failed for batch {size}, replicate {rep}")
            pair = {
                "batch_size": size,
                "replicate": rep,
                "order": list(order),
                "exact_text_parity": True,
                "independent_generation_s": independent["generation_s"],
                "shared_generation_s": shared["generation_s"],
                "speedup_ratio": independent["generation_s"] / shared["generation_s"],
                "independent_tokens_per_session": independent["generated_token_counts"],
                "shared_tokens_per_session": shared["generated_token_counts"],
                "independent_tokens": independent["generated_tokens"],
                "shared_tokens": shared["generated_tokens"],
                "independent_streamed_bytes": int(independent["metrics"].get("streamed_bytes", 0)),
                "shared_streamed_bytes": int(shared["metrics"].get("streamed_bytes", 0)),
                "independent_texts": independent["texts"],
            }
            pairs.append(pair)
            raw.append(pair)
        summaries.append({
            "batch_size": size,
            "replicates": len(pairs),
            "speedup_ratio_median": statistics.median(x["speedup_ratio"] for x in pairs),
            "independent_seconds_median": statistics.median(x["independent_generation_s"] for x in pairs),
            "shared_seconds_median": statistics.median(x["shared_generation_s"] for x in pairs),
            "exact_text_parity": all(x["exact_text_parity"] for x in pairs),
            "independent_streamed_bytes": [x["independent_streamed_bytes"] for x in pairs],
            "shared_streamed_bytes": [x["shared_streamed_bytes"] for x in pairs],
            "outputs_all_fully_used_four_token_budget": all(
                len(ids) == size * MAX_TOKENS
                for pair in pairs
                for ids in (pair["independent_tokens_per_session"], pair["shared_tokens_per_session"])
            ),
        })
    result = {
        "schema_version": 1,
        "protocol": str(protocol_path.relative_to(ROOT)),
        "host": {"platform": platform.platform(), "processor": platform.processor()},
        "inputs": {
            "checkpoint_sha256": sha256(CHECKPOINT),
            "pack_manifest_sha256": sha256(PACK / "manifest.json"),
            "pack_weights_sha256": sha256(PACK / "weights.bin"),
            "checkpoint_bytes": CHECKPOINT.stat().st_size,
            "pack_weight_bytes": (PACK / "weights.bin").stat().st_size,
        },
        "summaries": summaries,
        "raw_pairs": raw,
        "scope": "Exploratory two-pair-per-condition same-host replication on RWKV-7a deep-embedding variant; four-token generations; not a family-wide scaling estimate.",
    }
    results_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(results_path), "summaries": summaries}, indent=2))


if __name__ == "__main__":
    main()
