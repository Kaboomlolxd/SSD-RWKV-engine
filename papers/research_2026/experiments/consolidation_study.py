"""Frozen follow-up studies for the consolidated report, 30 October 2026.

Run with .venv-cpu/Scripts/python.exe from the repository root. Measurements
are sequential CPU runs. Existing evidence and engine code are never modified.
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["RWKV_CPU_THREADS"] = "1"
os.environ["RWKV_WARM_DISK_CACHE"] = "0"
os.environ["RWKV_DECODE_DISK_CACHE"] = "0"

import argparse
import ctypes
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from rwkv_ssd.backends.rwkvcpp import RWKVCppBackend
from rwkv_ssd.runtime.ggml_weight_bridge import (
    _convert_for_ggml, _native_payload, _native_tensor, _RWKV7_X_ORDER,
)
from rwkv_ssd.runtime.manifest import TensorEntry
from rwkv_ssd.runtime.pack_codec import (
    encode_scale_u8_grouped, decode_scale_u8_grouped_to_tensor,
)

OUT = ROOT / "papers/research_2026/evidence/2026-10-30"
TMP = ROOT / "_local_paper_studies/2026-10-30"
SEED = 20261030
MODELS = {
    "small": "rwkv7-g1d-0.1b-20260129-ctx8192",
    "large": "rwkv7-g1g-2.9b-20260526-ctx8192",
}
SOURCES = {
    "wikitext2_valid": "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/valid.txt",
    "ptb_valid": "https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb.valid.txt",
    "shakespeare": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
}


def write(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (name + ".json")
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def env():
    return {
        "date": "2026-10-30", "python": sys.version,
        "platform": platform.platform(), "torch": torch.__version__,
        "numpy": np.__version__, "native_threads": 1,
        "torch_threads": torch.get_num_threads(), "omp_threads": 4,
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()),
        "script_sha256": digest(__file__), "seed": SEED,
    }


def norm(name):
    return ".ln" in name or name.split(".", 2)[-1].startswith("ln")


class NumericalEvaluator:
    def __init__(self, size):
        self.checkpoint = ROOT / "test_model" / (MODELS[size] + ".pth")
        self.binary = ROOT / "test_model" / (MODELS[size] + "-FP16.bin")
        # Source matrices are mapped but never copied or quantized in this study.
        sd = torch.load(self.checkpoint, map_location="cpu", weights_only=True, mmap=True)
        self.backend = RWKVCppBackend()
        self.backend.load(str(self.binary), "cpu fp32", "cpu")
        self.model = self.backend._model
        self.controls = {
            n: t for n, t in sd.items()
            if n.startswith("blocks.") and self.model.tensor_nbytes(n) > 0
            and (t.squeeze().ndim < 2 or not n.endswith(".weight"))
        }
        layers = sorted({int(n.split(".")[1]) for n in sd if n.startswith("blocks.")})
        for layer in layers:
            n = f"blocks.{layer}.att.x_rwkvag"
            if self.model.tensor_nbytes(n) > 0:
                self.controls[n] = torch.cat([sd[f"blocks.{layer}.att.{s}"].flatten() for s in _RWKV7_X_ORDER])
        self.original = {n: self.payload(n, t) for n, t in self.controls.items()}
        self.layers = len(layers)
        self.inventory = [{"name": n, "elements": t.numel(), "normalization": norm(n),
                           "native_bytes": len(self.original[n])} for n, t in self.controls.items()]
        self.source = sd

    def payload(self, name, tensor):
        return _native_payload(_native_tensor(_convert_for_ggml(name, tensor),
            self.model.tensor_nbytes(name), name, self.model.tensor_type(name)))

    def policy(self, policy):
        for n, raw in self.original.items():
            self.model.set_tensor(n, raw)
        rows = []
        for n, t in self.controls.items():
            selected = policy != "native" and not ("dense_norm" in policy and norm(n))
            if policy == "norm_only_g128":
                selected = norm(n)
            if selected:
                group = 32 if "g32" in policy else 128
                blob = encode_scale_u8_grouped(t, group_size=group)
                entry = TensorEntry(n, 0, "float32", list(t.shape), 0, len(blob), 1,
                                    "streamed", dequant="scale_u8_grouped")
                decoded = decode_scale_u8_grouped_to_tensor(blob, entry, torch.device("cpu"))
                self.model.set_tensor(n, self.payload(n, decoded))
                size = len(blob)
            else:
                size = len(self.original[n])
            rows.append({"name": n, "quantized": selected, "stored_bytes": size})
        return {"controls": rows, "control_bytes": sum(r["stored_bytes"] for r in rows),
                "byte_scope": "Actual encoded control blobs including codec headers; native bytes for preserved targets. Excludes pack/container alignment. Both execution paths upload dense tensors."}


def prepare():
    TMP.mkdir(parents=True, exist_ok=True)
    datasets = []
    for label, url in SOURCES.items():
        path = TMP / (label + ".txt")
        if not path.exists():
            with urllib.request.urlopen(url, timeout=45) as stream:
                raw = stream.read(2_000_001)
            if len(raw) > 2_000_000:
                raise ValueError("Dataset exceeds 2 MB")
            path.write_bytes(raw)
        datasets.append({"name": label, "url": url, "bytes": path.stat().st_size, "sha256": digest(path)})
    protocol = {
        "status": "Fixed before candidate evaluation; selected after earlier pilot results",
        "hypothesis": "Preserving normalization lowers next-token loss versus all-control U8 g128",
        "small": {"windows_per_source": 4, "context": 64, "targets": 256,
                  "policies": ["native", "all_u8_g128", "u8_g128_dense_norm", "norm_only_g128", "u8_g32_dense_norm"]},
        "large": {"windows_per_source": 2, "context": 64, "targets": 128,
                  "policies": ["native", "all_u8_g128", "u8_g128_dense_norm"]},
        "selection": "Nonoverlapping equal-width source strata; seeded uniform start per stratum. Separate seed offset for model size. No old test-file windows are reused.",
        "datasets": datasets, "seed": SEED,
        "primary_contrast": "dense_norm g128 minus all_u8 g128; equal window weights",
        "interval": "5000 paired window bootstrap resamples; conditional on selected files and windows",
        "scope": "Two checkpoints, one host; validation files and one Shakespeare work. Training overlap unknown. Not whole-corpus or downstream quality.",
        "system_followup": "Unequal prompt lengths, simultaneous 1/2/4 sessions, 16 generated tokens, 5 alternating paired trials; fresh state per request, same API for both schedules. Warm page cache. Text equality, provider bytes, and timings recorded.",
        "environment": env(),
    }
    existing = OUT / "protocol.json"
    if existing.exists():
        raise FileExistsError("Protocol already exists; preserve it and its result identities")
    write("protocol", protocol)
    print("Protocol fixed", OUT / "protocol.json", flush=True)


def logp(logits):
    z = np.asarray(logits, dtype=np.float64)
    peak = z.max()
    return z - peak - np.log(np.exp(z - peak).sum())


def score(ev, spec):
    tokens = spec["tokens"]
    context = spec["context"]
    logits, state = ev.model.eval_sequence_in_chunks(tokens[:context], None, None, None, use_numpy=True)
    rows = []
    for i in range(spec["targets"]):
        rows.append({"target": int(tokens[context + i]), "nll": float(-logp(logits)[tokens[context + i]])})
        if i + 1 < spec["targets"]:
            logits, state = ev.model.eval(tokens[context + i], state, None, None, use_numpy=True)
    return {"dataset": spec["dataset"], "window": spec["window"],
            "mean_nll": statistics.mean(r["nll"] for r in rows),
            "state_bytes": np.asarray(state).nbytes, "rows": rows}


def quality(size):
    protocol = json.loads((OUT / "protocol.json").read_text())
    spec = protocol[size]
    ev = NumericalEvaluator(size)
    result = {"scope": protocol["scope"], "model": MODELS[size], "environment": env(),
        "checkpoint_sha256": digest(ev.checkpoint), "native_model_sha256": digest(ev.binary),
        "layers": ev.layers, "inventory": ev.inventory, "protocol_sha256": digest(OUT / "protocol.json"),
        "results": [], "windows": [], "complete": False}
    try:
        # Establish that restoring source controls reproduces the loaded native reference.
        ids = ev.backend._encode_fn("An exact dense control round trip.")
        before, bs = ev.model.eval_sequence_in_chunks(ids, None, None, None, use_numpy=True)
        ev.policy("native")
        after, ass = ev.model.eval_sequence_in_chunks(ids, None, None, None, use_numpy=True)
        result["roundtrip"] = {"logits_exact": bool(np.array_equal(before, after)),
                               "state_exact": bool(np.array_equal(bs, ass))}
        if not all(result["roundtrip"].values()):
            raise AssertionError("Dense control round trip differs from native reference")
        rng = np.random.default_rng(SEED + (size == "large"))
        for ds in protocol["datasets"]:
            path = TMP / (ds["name"] + ".txt")
            if digest(path) != ds["sha256"]:
                raise ValueError("Dataset identity changed")
            ids = ev.backend._encode_fn(path.read_text(encoding="utf-8"))
            count = spec["windows_per_source"]
            width = spec["context"] + spec["targets"]
            for w in range(count):
                lo = len(ids) * w // count
                hi = len(ids) * (w + 1) // count - width
                start = int(rng.integers(lo, hi + 1))
                tokens = ids[start:start + width]
                result["windows"].append({"dataset": ds["name"], "window": w,
                    "start": start, "context": spec["context"], "targets": spec["targets"],
                    "tokens": tokens, "token_sha256": hashlib.sha256(np.asarray(tokens, dtype="<i4").tobytes()).hexdigest()})
        write("quality_" + size, result)
        for policy in spec["policies"]:
            accounting = ev.policy(policy)
            started = time.perf_counter()
            windows = []
            for w in result["windows"]:
                windows.append(score(ev, w))
                print(size, policy, w["dataset"], w["window"], "NLL", windows[-1]["mean_nll"], flush=True)
            result["results"].append({"policy": policy, **accounting, "windows": windows,
                "mean_nll": statistics.mean(w["mean_nll"] for w in windows),
                "elapsed_seconds": time.perf_counter() - started})
            write("quality_" + size, result)
        result["complete"] = True
        write("quality_" + size, result)
    finally:
        ev.backend.close()


def systems():
    from rwkv_ssd.runtime.config import EngineConfig
    from rwkv_ssd.runtime.engine import InferenceEngine
    prompts = ["Hello", "Explain why recurrent state is independent of context length.",
               "A storage system moves weights through a bounded cache. Describe the tradeoff between retaining decoded weights and reading packed data again.",
               "The cat sat on the mat."]
    cfg = EngineConfig(pack_dir=ROOT / "test_model/runtime_pack",
        checkpoint_path=str(ROOT / "test_model" / (MODELS["small"] + "-FP16.bin")),
        backend="rwkvcpp", mode="streaming", device="cpu", max_tokens=16,
        greedy=True, verify_hash=False, prefetch_enabled=False,
        cache_format="none", decode_disk_cache="0")
    result = {"scope": "Warm same-API completion comparison for unequal prompt lengths; not arrivals or physical SSD traffic",
              "environment": env(), "rows": [], "tokens_per_session": 16, "complete": False}
    with InferenceEngine(cfg) as engine:
        result["prompt_tokens"] = [len(engine.backend._encode_fn(p)) for p in prompts]
        for size in [1, 2, 4]:
            selected = prompts[:size]
            for p in selected:
                engine.generate_batch([p], max_tokens=16)
            engine.generate_batch(selected, max_tokens=16)
            trials = []
            for repeat in range(5):
                row = {"repeat": repeat, "outputs": {}, "metrics": {}}
                for mode in (["singleton", "shared"] if repeat % 2 == 0 else ["shared", "singleton"]):
                    start = time.perf_counter()
                    if mode == "singleton":
                        texts, metrics = [], []
                        for p in selected:
                            texts.append(engine.generate_batch([p], max_tokens=16)[0])
                            metrics.append(engine.metrics.to_dict())
                    else:
                        texts = engine.generate_batch(selected, max_tokens=16)
                        metrics = [engine.metrics.to_dict()]
                    row[mode + "_seconds"] = time.perf_counter() - start
                    row["outputs"][mode] = texts
                    row["metrics"][mode] = metrics
                row["text_exact"] = row["outputs"]["singleton"] == row["outputs"]["shared"]
                if not row["text_exact"]:
                    raise AssertionError("Text parity failed")
                trials.append(row)
                print("sessions", size, "trial", repeat, row["singleton_seconds"], row["shared_seconds"], flush=True)
            result["rows"].append({"sessions": size, "trials": trials})
            write("systems", result)
    result["complete"] = True
    write("systems", result)


def summarize():
    protocol = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
    result = {
        # Preserve the environment and source hash tied to the recorded runs.
        # The separate field identifies this later, summary-only invocation.
        "environment": protocol["environment"],
        "analysis_environment": env(),
        "protocol_sha256": digest(OUT / "protocol.json"),
        "quality": {},
        "systems": [],
    }
    for size in MODELS:
        path = OUT / ("quality_" + size + ".json")
        if not path.exists():
            continue
        raw = json.loads(path.read_text())
        if not raw["complete"]:
            raise ValueError("Incomplete run: " + size)
        policies = {r["policy"]: r for r in raw["results"]}
        base = policies["native"]
        summary = {"targets_per_policy": sum(len(w["rows"]) for w in base["windows"]),
                   "windows": len(base["windows"]), "policies": [], "contrasts": []}
        for name, r in policies.items():
            ds = np.array([a["mean_nll"] - b["mean_nll"] for a, b in zip(r["windows"], base["windows"])])
            summary["policies"].append({"policy": name, "mean_nll": r["mean_nll"],
                "delta_vs_native": float(ds.mean()), "control_bytes": r["control_bytes"]})
        for a, b in [("u8_g128_dense_norm", "all_u8_g128"), ("u8_g128_dense_norm", "native")]:
            ds = np.array([x["mean_nll"] - y["mean_nll"] for x, y in zip(policies[a]["windows"], policies[b]["windows"])])
            rng = np.random.default_rng(SEED)
            boot = ds[rng.integers(0, len(ds), (5000, len(ds)))].mean(axis=1)
            by_source = {}
            for source in SOURCES:
                vals = [float(v) for v, w in zip(ds, base["windows"]) if w["dataset"] == source]
                by_source[source] = statistics.mean(vals)
            summary["contrasts"].append({"candidate": a, "reference": b,
                "mean_delta": float(ds.mean()), "bootstrap95": np.quantile(boot, [.025, .975]).tolist(),
                "negative_windows": int((ds < 0).sum()), "by_source": by_source, "window_deltas": ds.tolist()})
        result["quality"][size] = summary
    path = OUT / "systems.json"
    if path.exists():
        raw = json.loads(path.read_text())
        if not raw["complete"]:
            raise ValueError("Incomplete systems run")
        for r in raw["rows"]:
            pairs = [t["singleton_seconds"] / t["shared_seconds"] for t in r["trials"]]
            one = statistics.median(t["singleton_seconds"] for t in r["trials"])
            shared = statistics.median(t["shared_seconds"] for t in r["trials"])
            result["systems"].append({"sessions": r["sessions"], "singleton_median": one,
                "shared_median": shared, "ratio_of_medians": one / shared,
                "paired_range": [min(pairs), max(pairs)], "text_exact_all": all(t["text_exact"] for t in r["trials"]),
                "provider_streamed_bytes": {
                    mode: int(statistics.median(sum(m.get("streamed_bytes", 0) for m in t["metrics"][mode])
                         for t in r["trials"])) for mode in ["singleton", "shared"]}})
    write("summary", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["prepare", "quality-small", "quality-large", "systems", "summarize"])
    args = parser.parse_args()
    if args.study.startswith("quality-"):
        quality(args.study.split("-")[1])
    else:
        globals()[args.study]()
