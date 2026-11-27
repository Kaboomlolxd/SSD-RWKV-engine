"""Paired concurrency-scaling study for layer-outer RWKV-7 generation."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.chatrwkv_greedy import make_chatrwkv_engine

CHECKPOINT = ROOT / "test_model/rwkv7-g1d-0.1b-20260129-ctx8192.pth"
PACK = ROOT / "test_model/runtime_pack"
OUT_DIR = ROOT / "papers/research_2026/evidence/2026-11-25-shared-scaling"
PROMPTS = [
    "Hello. Reply in one short sentence.",
    "Explain why a recurrent model keeps state between tokens.",
    "Give one practical use for a small language model.",
    "Describe a careful scientific measurement in plain language.",
    "What tradeoff does lower memory use create for inference speed?",
    "Write a concise note about a rainy afternoon.",
    "Name one way to make a software experiment reproducible.",
    "Why might a server process several independent requests together?",
]
SIZES = (1, 2, 4, 8)
MAX_TOKENS = 4
REPLICATES = 4


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def generation(
    mode: str,
    prompts: list[str],
    *,
    pack: Path = PACK,
    checkpoint: Path = CHECKPOINT,
) -> dict[str, Any]:
    started = time.perf_counter()
    engine = make_chatrwkv_engine(
        pack, checkpoint, mode="streaming", max_tokens=MAX_TOKENS
    )
    load_s = time.perf_counter() - started
    try:
        generated_token_counts: list[int] = []
        original_decode = engine.backend.decode_text

        def count_decoded_tokens(token_ids: list[int]) -> str:
            generated_token_counts.append(len(token_ids))
            return original_decode(token_ids)

        # Observe the exact token lists returned by the generation path
        # without changing their decoding or model execution.
        engine.backend.decode_text = count_decoded_tokens
        started = time.perf_counter()
        per_call_metrics: list[dict[str, Any]] = []
        if mode == "independent":
            texts = []
            for prompt in prompts:
                texts.append(engine.generate(prompt))
                per_call_metrics.append(engine.metrics.to_dict())
        elif mode == "shared":
            texts = engine.generate_batch(prompts, max_tokens=MAX_TOKENS)
            per_call_metrics.append(engine.metrics.to_dict())
        else:
            raise ValueError(mode)
        wall_s = time.perf_counter() - started
        # `generate()` resets its collector per request. Sum additive provider
        # counters across the independent requests; retaining only the final
        # request would undercount by the batch size.
        additive = (
            "generated_tokens",
            "streamed_bytes",
            "weight_sweeps",
            "weight_layer_loads",
            "page_cache_prefetch_skips",
            "prefetch_overlaps",
            "cache_hits",
            "provider_cache_evictions",
        )
        metrics = dict(per_call_metrics[-1])
        if mode == "independent":
            for name in additive:
                values = [row.get(name) for row in per_call_metrics]
                if all(isinstance(value, (int, float)) for value in values):
                    metrics[name] = sum(values)
        return {
            "mode": mode,
            "load_s": load_s,
            "generation_s": wall_s,
            "texts": texts,
            "generated_token_counts": generated_token_counts,
            "generated_tokens": sum(generated_token_counts),
            "metrics": metrics,
            "per_call_metrics": per_call_metrics,
        }
    finally:
        engine.close()


def bootstrap_median(values: list[float], *, seed: int = 20261125) -> list[float]:
    rng = random.Random(seed)
    n = len(values)
    draws = [statistics.median(rng.choices(values, k=n)) for _ in range(20000)]
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--counters-only",
        action="store_true",
        help="Run one counter audit pair per batch size and write counters.json.",
    )
    parser.add_argument("--pack", type=Path, default=PACK)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    pack = args.pack.resolve()
    checkpoint = args.checkpoint.resolve()
    out_dir = args.out_dir.resolve()
    if not (pack / "manifest.json").is_file() or not (pack / "weights.bin").is_file():
        raise FileNotFoundError(f"complete runtime pack required: {pack}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    raw: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for size in SIZES:
        prompts = PROMPTS[:size]
        if args.counters_only:
            order = ("independent", "shared") if size % 2 else ("shared", "independent")
            by_mode = {
                mode: generation(mode, prompts, pack=pack, checkpoint=checkpoint)
                for mode in order
            }
            if by_mode["independent"]["texts"] != by_mode["shared"]["texts"]:
                raise RuntimeError(f"counter audit parity failed at batch size {size}")
            raw.append({
                "batch_size": size,
                "exact_text_parity": True,
                "independent_metrics": by_mode["independent"]["metrics"],
                "independent_per_prompt_metrics": by_mode["independent"]["per_call_metrics"],
                "shared_metrics": by_mode["shared"]["metrics"],
                "independent_generated_tokens": by_mode["independent"]["generated_tokens"],
                "shared_generated_tokens": by_mode["shared"]["generated_tokens"],
                "independent_per_session_tokens": by_mode["independent"]["generated_token_counts"],
                "shared_per_session_tokens": by_mode["shared"]["generated_token_counts"],
                "texts": by_mode["independent"]["texts"],
                "order": list(order),
            })
            continue

        # Discard one run in each mode to warm model code paths and OS cache.
        warm_i = generation("independent", prompts, pack=pack, checkpoint=checkpoint)
        warm_b = generation("shared", prompts, pack=pack, checkpoint=checkpoint)
        if warm_i["texts"] != warm_b["texts"]:
            raise RuntimeError(f"warmup parity failed at batch size {size}")
        pairs: list[dict[str, Any]] = []
        for rep in range(REPLICATES):
            order = ("independent", "shared") if rep % 2 == 0 else ("shared", "independent")
            by_mode: dict[str, dict[str, Any]] = {}
            for mode in order:
                by_mode[mode] = generation(mode, prompts, pack=pack, checkpoint=checkpoint)
            parity = by_mode["independent"]["texts"] == by_mode["shared"]["texts"]
            if not parity:
                raise RuntimeError(f"measured parity failed at size {size}, replicate {rep}")
            ind = by_mode["independent"]
            bat = by_mode["shared"]
            ratio = ind["generation_s"] / bat["generation_s"]
            pair = {
                "replicate": rep,
                "order": list(order),
                "exact_text_parity": parity,
                "independent_generation_s": ind["generation_s"],
                "shared_generation_s": bat["generation_s"],
                "speedup_ratio": ratio,
                "independent_load_s": ind["load_s"],
                "shared_load_s": bat["load_s"],
                "independent_metrics": ind["metrics"],
                "shared_metrics": bat["metrics"],
                "independent_generated_tokens": ind["generated_tokens"],
                "shared_generated_tokens": bat["generated_tokens"],
                "independent_per_session_tokens": ind["generated_token_counts"],
                "shared_per_session_tokens": bat["generated_token_counts"],
                "texts": ind["texts"],
            }
            pairs.append(pair)
            raw.append({"batch_size": size, **pair})
        ratios = [x["speedup_ratio"] for x in pairs]
        ind_times = [x["independent_generation_s"] for x in pairs]
        shared_times = [x["shared_generation_s"] for x in pairs]
        summaries.append({
            "batch_size": size,
            "replicates": REPLICATES,
            "exact_text_parity_all_replicates": all(x["exact_text_parity"] for x in pairs),
            "speedup_ratio_median": statistics.median(ratios),
            "speedup_ratio_percentile_bootstrap95": bootstrap_median(ratios, seed=20261125 + size),
            "speedup_ratios": ratios,
            "independent_generated_tokens_per_replicate": [
                x["independent_generated_tokens"] for x in pairs
            ],
            "shared_generated_tokens_per_replicate": [
                x["shared_generated_tokens"] for x in pairs
            ],
            "independent_generation_s_median": statistics.median(ind_times),
            "shared_generation_s_median": statistics.median(shared_times),
            "independent_aggregate_tok_s_median": size * MAX_TOKENS / statistics.median(ind_times),
            "shared_aggregate_tok_s_median": size * MAX_TOKENS / statistics.median(shared_times),
        })

    record = {
        "schema_version": 1,
        "protocol": str(out_dir.relative_to(ROOT) / "protocol.json")
        if out_dir.is_relative_to(ROOT)
        else str(out_dir / "protocol.json"),
        "host": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": sys.version,
            "torch": torch.__version__,
            "cpu_count": os.cpu_count(),
        },
        "inputs": {
            "checkpoint_sha256": sha256(checkpoint),
            "pack_weights_sha256": sha256(pack / "weights.bin"),
            "manifest_sha256": sha256(pack / "manifest.json"),
            "checkpoint_bytes": checkpoint.stat().st_size,
            "pack_weight_bytes": (pack / "weights.bin").stat().st_size,
            "checkpoint_path": str(checkpoint.relative_to(ROOT)) if checkpoint.is_relative_to(ROOT) else str(checkpoint),
            "pack_path": str(pack.relative_to(ROOT)) if pack.is_relative_to(ROOT) else str(pack),
        },
        "workload": {
            "backend": "chatrwkv",
            "device": "cpu",
            "mode": "streaming",
            "max_new_tokens_per_session": MAX_TOKENS,
            "prompts": PROMPTS,
            "warmup_runs_per_mode_and_size": 1,
            "counterbalanced_order": True,
            "replicates_per_mode_and_size": REPLICATES,
            "scope": "warm host file/page cache; logical provider counters only",
        },
        "summary": summaries,
        "raw": raw,
    }
    out_name = "counters.json" if args.counters_only else "results.json"
    out = out_dir / out_name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "summary": summaries}, indent=2))


if __name__ == "__main__":
    main()
