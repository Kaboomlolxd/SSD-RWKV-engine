"""Check every session at the native shared-sweep boundary, without timing.

Instrument the existing batch API to retain all returned states and logits.
The production backend normally publishes only the first session's state.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "papers/research_2026/evidence/2026-11-12-shared-parity"
PACK = "test_model/runtime_pack"
MODEL = "test_model/rwkv7-g1d-0.1b-20260129-ctx8192-FP16.bin"
PROMPTS = ["Hello", "Explain why recurrent state is independent of context length.",
    "A storage system moves weights through a bounded cache. Describe the tradeoff between retaining decoded weights and reading packed data again.",
    "The cat sat on the mat."]
ENV = {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
       "RWKV_CPU_THREADS": "1", "RWKVCPP_LAYER_CACHE_BYTES": "0",
       "RWKV_WARM_DISK_CACHE": "0", "RWKV_DECODE_DISK_CACHE": "0",
       "RWKVCPP_NATIVE_LAYER_PACKED_HEAD": "0"}


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(out):
    files = [MODEL, PACK + "/manifest.json", PACK + "/weights.bin",
             "backends/rwkvcpp_ref/build/bin/librwkv.dll", "rwkv_ssd/backends/rwkvcpp.py",
             "rwkv_ssd/runtime/engine.py", "rwkv_ssd/runtime/weight_provider.py",
             "rwkv_ssd/runtime/pack_codec.py"]
    write_new(out / "protocol.json", {
        "status": "Frozen before the new parity experiment; October timing results already known",
        "runner_sha256": digest(__file__), "inputs": {p: digest(ROOT / p) for p in files},
        "prompts": PROMPTS, "batch_sizes": [1, 2, 4], "output_tokens": 16,
        "comparator": "Four singleton generate_batch calls versus generate_batch at sizes one, two and four, fresh state per call",
        "capture": "Wrap existing _layer_advance_batch_sequences and _layer_advance_batch to copy every returned session state and logit array. Wrap generate_greedy_batch_streaming to retain token IDs. Do not change arithmetic or outputs.",
        "checks": "Every predicted-token position: token equality, state byte equality, logit byte equality, finite values, maximum absolute and relative L2 logit error. Diagnostic allclose uses atol=rtol=1e-5. Publish failures too.",
        "positions": "Prefill endpoint plus 15 consumed generated tokens, before the final pending output token. Seven session comparisons, 112 positions.",
        "scope": "Deterministic correctness diagnostic on one 0.1B model and four fixed prompts. No new timing or service-throughput claim.",
        "environment": ENV})
    print("Shared-session parity protocol frozen", flush=True)


def run(out):
    import numpy as np
    protocol = read(out / "protocol.json")
    if protocol["runner_sha256"] != digest(__file__):
        raise ValueError("Runner changed")
    for name, expected in protocol["inputs"].items():
        if digest(ROOT / name) != expected:
            raise ValueError("Input changed: " + name)
    if (out / "results.json").exists():
        raise FileExistsError(out / "results.json")
    import torch
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    from rwkv_ssd.runtime.config import EngineConfig
    from rwkv_ssd.runtime.engine import InferenceEngine
    engine = InferenceEngine(EngineConfig(pack_dir=ROOT / PACK, checkpoint_path=str(ROOT / MODEL),
        backend="rwkvcpp", mode="streaming", device="cpu", max_tokens=16,
        greedy=True, state_cache=False, prefetch_enabled=False, cache_format="none", decode_disk_cache="0"))
    result = {"complete": False, "protocol_sha256": digest(out / "protocol.json"),
        "environment": {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
            "platform": platform.platform(), "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()), "variables": ENV},
        "comparisons": []}
    def array_hash(a):
        return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()
    try:
        engine.load()
        b = engine.backend
        if not b._native_layer_streaming_active():
            raise AssertionError("Expected native layer streaming")
        orig_prefill, orig_step, orig_generate = b._layer_advance_batch_sequences, b._layer_advance_batch, b.generate_greedy_batch_streaming
        captured, generated = [], []
        def snapshot(pair):
            logits, states = pair
            captured.append(([np.asarray(x).copy() for x in logits], [np.asarray(x).copy() for x in states]))
            return pair
        def prefill(*a, **kw):
            return snapshot(orig_prefill(*a, **kw))
        def step(*a, **kw):
            return snapshot(orig_step(*a, **kw))
        def generate(*a, **kw):
            answer = orig_generate(*a, **kw)
            generated.extend([list(ids) for ids in answer])
            return answer
        b._layer_advance_batch_sequences, b._layer_advance_batch, b.generate_greedy_batch_streaming = prefill, step, generate
        references = []
        result["prompt_tokens"] = [b._encode_fn(p) for p in PROMPTS]
        for prompt in PROMPTS:
            captured.clear()
            generated.clear()
            texts = engine.generate_batch([prompt], max_tokens=16)
            references.append({"tokens": list(generated[0]), "text": texts[0],
                "positions": [(logits[0], states[0]) for logits, states in captured]})
            print("Singleton captured", len(references), flush=True)
        for size in protocol["batch_sizes"]:
            captured.clear()
            generated.clear()
            texts = engine.generate_batch(PROMPTS[:size], max_tokens=16)
            if len(captured) != 16 or len(generated) != size:
                raise AssertionError("Unexpected capture count")
            for session in range(size):
                ref = references[session]
                rows = []
                for i, (logits, states) in enumerate(captured):
                    a, sa = ref["positions"][i]
                    z, sz = logits[session], states[session]
                    d = np.asarray(z, dtype=np.float64) - np.asarray(a, dtype=np.float64)
                    rows.append({"position": i, "reference_token": ref["tokens"][i], "shared_token": generated[session][i],
                        "state_bytes": sa.nbytes, "state_exact": bool(np.array_equal(sa, sz)),
                        "state_sha256_reference": array_hash(sa), "state_sha256_shared": array_hash(sz),
                        "logits_exact": bool(np.array_equal(a, z)), "logits_allclose_1e5": bool(np.allclose(a, z, atol=1e-5, rtol=1e-5)),
                        "logits_finite": bool(np.isfinite(a).all() and np.isfinite(z).all()),
                        "logits_max_abs": float(np.abs(d).max()),
                        "logits_relative_l2": float(np.linalg.norm(d) / max(np.linalg.norm(a.astype(np.float64)), 1e-30)),
                        "logits_sha256_reference": array_hash(a), "logits_sha256_shared": array_hash(z)})
                result["comparisons"].append({"batch_size": size, "session": session,
                    "reference_tokens": ref["tokens"], "shared_tokens": list(generated[session]),
                    "tokens_exact": ref["tokens"] == generated[session], "text_exact": ref["text"] == texts[session], "positions": rows})
            print("Shared batch compared", size, flush=True)
        rows = [r for c in result["comparisons"] for r in c["positions"]]
        result["summary"] = {"session_comparisons": len(result["comparisons"]), "positions": len(rows),
            "all_tokens_exact": all(c["tokens_exact"] for c in result["comparisons"]),
            "all_text_exact": all(c["text_exact"] for c in result["comparisons"]),
            "all_states_exact": all(r["state_exact"] for r in rows),
            "all_logits_exact": all(r["logits_exact"] for r in rows),
            "all_logits_allclose_1e5": all(r["logits_allclose_1e5"] for r in rows),
            "all_logits_finite": all(r["logits_finite"] for r in rows),
            "maximum_logit_absolute_error": max(r["logits_max_abs"] for r in rows),
            "maximum_logit_relative_l2": max(r["logits_relative_l2"] for r in rows)}
        result["complete"] = True
        write_new(out / "results.json", result)
        print(json.dumps(result["summary"], indent=2), flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["prepare", "run"])
    p.add_argument("--output-dir", type=Path, default=OUT)
    args = p.parse_args()
    for k in list(os.environ):
        if k.startswith("RWKV"):
            os.environ.pop(k)
    os.environ.update(ENV)
    (prepare if args.command == "prepare" else run)(args.output_dir)
