"""Artifact-bound compact-pack evaluation, 12 November 2026.

Prepare once before scoring. Run each quality treatment and timing replicate
in a fresh process. Never replace a completed record. Analysis needs only NumPy
and the saved evidence; native reruns need the identified local inputs.
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
DEFAULT_OUT = ROOT / "papers/research_2026/evidence/2026-11-12-practical"
BASE = "test_model/rwkv7-g1g-2.9b-20260526-ctx8192"
PACK = "test_model/runtime_pack_2.9b_grouped_quality"
CONFIGS = {
    "fp16_resident": {"mode": "resident", "native_file": BASE + "-FP16.bin"},
    "g32_streaming": {"mode": "streaming", "native_file": BASE + "-FP16.bin"},
    "q4k_resident": {"mode": "resident", "native_file": BASE + "-Q4_K.bin"},
}
ENV = {
    "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
    "RWKV_CPU_THREADS": "4", "RWKV_WARM_DISK_CACHE": "0",
    "RWKV_DECODE_DISK_CACHE": "0", "RWKVCPP_LAYER_CACHE_BYTES": "0",
    "RWKVCPP_NATIVE_LAYER_PACKED_HEAD": "0", "RWKV_STREAM_LAYER_CACHE": "0",
    "RWKV_PROMOTE_FULL_Z": "0", "RWKVCPP_GPU_LAYERS": "0",
}
SEED = 2026111201


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_new(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def controlled_env():
    # Clear inherited tuning, including presets that would change the plan.
    for key in list(os.environ):
        if key.startswith("RWKV"):
            os.environ.pop(key)
    os.environ.update(ENV)


def environment():
    return {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "python": sys.version, "platform": platform.platform(),
            "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()),
            "runner_sha256": digest(__file__), "controlled_environment": ENV}


def prepare(out):
    import numpy as np
    old = ROOT / "papers/research_2026/evidence/2026-10-30"
    source_specs = read(old / "protocol.json")["datasets"]
    inputs = [BASE + ".pth", BASE + "-FP16.bin", BASE + "-Q4_K.bin",
              PACK + "/manifest.json", PACK + "/meta.json", PACK + "/weights.bin",
              "backends/rwkvcpp_ref/build/bin/librwkv.dll"]
    # Include the native Python binding and the complete engine Python tree.
    sources = sorted(set(str(p.relative_to(ROOT)).replace("\\", "/")
        for folder in [ROOT / "rwkv_ssd", ROOT / "backends/rwkvcpp_ref/python"]
        for p in folder.rglob("*.py")))
    identities = {name: {"sha256": digest(ROOT / name), "bytes": (ROOT / name).stat().st_size}
                  for name in inputs + sources}
    protocol = {
        "status": "Frozen before candidate scoring, after inspecting historical smoke checks and numerical studies",
        "question": "What file-size, text-loss, request-time and whole-process-memory tradeoffs does the deployed 2.9B g32 pack offer against native FP16 and Q4_K?",
        "configs": CONFIGS, "pack": PACK, "identity": identities,
        "sources": source_specs, "windows_per_source": 2, "context": 64, "targets": 64,
        "selection": "Seeded uniform start in each of two equal token strata; reject overlap with recorded October small/large windows and November normalization windows. Save all windows before scoring.",
        "primary_quality_measure": "Equal-window mean next-token NLL difference to native FP16. Six windows, 384 targets per configuration. All input tokens teacher forced; state reset per window.",
        "uncertainty": "5000 paired window bootstrap resamples, ordinary and within each fixed source. Descriptive conditional intervals; no equivalence threshold, no full-corpus or downstream claim.",
        "quality_order": list(CONFIGS), "seed": SEED,
        "timing_order": [list(CONFIGS), ["q4k_resident", "fp16_resident", "g32_streaming"],
                         ["g32_streaming", "q4k_resident", "fp16_resident"]],
        "timing": {"prompt": "Write a short explanation of why recurrent models can be useful for local applications.",
                   "output_tokens": 16, "requests_per_fresh_process": 2, "replicates": 3,
                   "warmth": "Sequentially read active weight files before load. First request and second request reported. OS cache warmth attempted, not device-cold storage.",
                   "memory": "Windows current and peak working set from GetProcessMemoryInfo, plus 25-ms RSS samples over load and requests. Includes interpreter, backend, globals and resident file pages; excludes other processes and system-wide page cache.",
                   "scope": "Fixed workload on one CPU host. No equal-memory budget, arrival process, energy, business-cost or physical-storage claim."},
        "engine_config": {"backend": "rwkvcpp", "device": "cpu", "strategy": "cpu fp32",
                          "cache_format": "none", "decode_disk_cache": "0", "prefetch_enabled": False,
                          "state_cache": False, "residency_policy": "static"},
        "resident_harness": "All rows open the same manifest and pack mapping. Resident rows execute only their native checkpoint; the mapped compact payload is not used. Report active weight-file sizes separately from harness files.",
        "environment": environment(), "numpy": np.__version__,
    }
    write_new(out / "protocol.json", protocol)
    # The tokenizer does not load a model or score any candidate.
    sys.path.insert(0, str(ROOT / "backends/rwkvcpp_ref/python"))
    from rwkv_cpp import rwkv_world_tokenizer
    _, encode = rwkv_world_tokenizer.get_world_tokenizer_v20230424()
    prior = []
    for name in [old / "quality_small.json", old / "quality_large.json",
                 ROOT / "papers/research_2026/evidence/2026-11-12/normalization_windows.json"]:
        obj = read(name)
        prior.extend(obj if isinstance(obj, list) else obj["windows"])
    rng = np.random.default_rng(SEED)
    windows = []
    width = protocol["context"] + protocol["targets"]
    for source in source_specs:
        path = ROOT / "_local_paper_studies/2026-10-30" / (source["name"] + ".txt")
        if digest(path) != source["sha256"]:
            raise ValueError("Source file changed: " + source["name"])
        tokens = encode(path.read_text(encoding="utf-8"))
        for index in range(2):
            low, high = len(tokens) * index // 2, len(tokens) * (index + 1) // 2 - width
            for _ in range(10000):
                start = int(rng.integers(low, high + 1))
                if not any(w["dataset"] == source["name"] and start < w["start"] + w["context"] + w["targets"]
                           and w["start"] < start + width for w in prior):
                    break
            else:
                raise ValueError("No disjoint window")
            chosen = tokens[start:start + width]
            windows.append({"dataset": source["name"], "window": index, "start": start,
                            "context": protocol["context"], "targets": protocol["targets"],
                            "tokens": chosen, "token_sha256": hashlib.sha256(np.asarray(chosen, dtype="<i4").tobytes()).hexdigest()})
    write_new(out / "windows.json", windows)
    print("Frozen protocol and six disjoint windows", flush=True)


def validate_protocol(out, native=False):
    protocol = read(out / "protocol.json")
    if protocol["environment"]["runner_sha256"] != digest(__file__):
        raise ValueError("Runner differs from frozen protocol")
    if native:
        for name, spec in protocol["identity"].items():
            path = ROOT / name
            if path.stat().st_size != spec["bytes"] or digest(path) != spec["sha256"]:
                raise ValueError("Input changed: " + name)
    return protocol


def open_engine(config, protocol):
    import torch
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    from rwkv_ssd.runtime.config import EngineConfig
    from rwkv_ssd.runtime.engine import InferenceEngine
    spec = CONFIGS[config]
    return InferenceEngine(EngineConfig(pack_dir=ROOT / PACK,
        checkpoint_path=str(ROOT / spec["native_file"]), mode=spec["mode"],
        max_tokens=protocol["timing"]["output_tokens"], **protocol["engine_config"]))


def plan_record(engine):
    import torch
    b = engine.backend
    active = bool(b._native_layer_streaming_active())
    return {"native_layer_streaming": active, "native_u8": bool(getattr(b._model, "supports_native_u8", False)),
            "native_cache": b.native_layer_cache_stats(), "resolved_pack": str(engine.config.pack_dir),
            "resolved_cache_format": engine.config.cache_format,
            "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
            "globals": {n: {"shape": list(t.shape), "dtype": str(t.dtype), "bytes": t.numel() * t.element_size()}
                        for n, t in b._layer_global_weights.items()}}


def quality(out, config):
    import numpy as np
    protocol = validate_protocol(out, native=True)
    output = out / ("quality_" + config + ".json")
    if output.exists():
        raise FileExistsError(output)
    engine = open_engine(config, protocol)
    engine.load()
    b = engine.backend
    layer = b._native_layer_streaming_active()
    if layer != (CONFIGS[config]["mode"] == "streaming"):
        raise AssertionError("Unexpected execution plan")
    if layer:
        from rwkv_ssd.runtime.layer_keys import manifest_block_layers
        provider = engine._get_or_create_streaming_provider()
        by_layer = engine.manifest.by_layer()
        layer_ids = manifest_block_layers(engine.manifest)
        b._load_layer_global_weights(provider, by_layer)
    result = {"complete": False, "config": config, "environment": environment(),
              "protocol_sha256": digest(out / "protocol.json"), "windows_sha256": digest(out / "windows.json"), "windows": []}
    try:
        for spec in read(out / "windows.json"):
            started = time.perf_counter()
            tokens, context = spec["tokens"], spec["context"]
            if layer:
                b._layer_reset_state(None)
                logits = b._layer_advance_sequence(tokens[:context], provider, by_layer, layer_ids, None)
            else:
                logits, state = b._model.eval_sequence_in_chunks(tokens[:context], None, None, None, use_numpy=True)
            rows = []
            for i in range(spec["targets"]):
                z = np.asarray(logits, dtype=np.float64)
                if not np.isfinite(z).all():
                    raise ValueError("Nonfinite logits")
                lp = z - z.max()
                lp -= np.log(np.exp(lp).sum())
                target = int(tokens[context + i])
                top10 = np.argsort(z)[-10:][::-1].tolist()
                rows.append({"target": target, "nll": float(-lp[target]), "top1": int(top10[0]), "top10": top10})
                if i + 1 < spec["targets"]:
                    if layer:
                        logits = b._layer_advance_token(target, provider, by_layer, layer_ids, None)
                    else:
                        logits, state = b._model.eval(target, state, None, None, use_numpy=True)
            final_state = b._layer_flat_state() if layer else state
            result["windows"].append({"dataset": spec["dataset"], "window": spec["window"],
                "mean_nll": statistics.mean(r["nll"] for r in rows), "rows": rows,
                "state_bytes": np.asarray(final_state).nbytes,
                "state_sha256": hashlib.sha256(np.asarray(final_state).tobytes()).hexdigest(),
                "elapsed_seconds": time.perf_counter() - started})
            (out / ("quality_" + config + ".partial.json")).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(config, spec["dataset"], spec["window"], result["windows"][-1]["mean_nll"], flush=True)
        result.update(complete=True, plan=plan_record(engine))
        write_new(output, result)
    finally:
        engine.close()


class MemoryCounters(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
        (n, ctypes.c_size_t) for n in ["peak_rss", "rss", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "commit", "peak_commit", "private"]]


def memory():
    counters = MemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = wintypes.HANDLE
    get = ctypes.windll.psapi.GetProcessMemoryInfo
    get.argtypes = [wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD]
    get.restype = wintypes.BOOL
    if not get(k.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise OSError("GetProcessMemoryInfo failed")
    return {n: int(getattr(counters, n)) for n in ["rss", "peak_rss", "commit", "peak_commit", "private"]}


def timing(out, config, replicate):
    protocol = validate_protocol(out, native=True)
    output = out / f"timing_{replicate}_{config}.json"
    if output.exists():
        raise FileExistsError(output)
    engine = open_engine(config, protocol)
    active = [ROOT / CONFIGS[config]["native_file"]]
    if CONFIGS[config]["mode"] == "streaming":
        active.append(ROOT / PACK / "weights.bin")
    for path in active:
        with path.open("rb") as f:
            while f.read(8 * 1024 * 1024):
                pass
    gc.collect()
    baseline = memory()
    samples, stop = [], threading.Event()
    started, phase = time.perf_counter(), ["load"]
    def sample():
        while not stop.is_set():
            samples.append({"elapsed_seconds": time.perf_counter() - started, "phase": phase[0], **memory()})
            stop.wait(0.025)
    worker = threading.Thread(target=sample, daemon=True)
    worker.start()
    result = {"complete": False, "config": config, "replicate": replicate, "environment": environment(),
              "protocol_sha256": digest(out / "protocol.json"), "baseline": baseline, "requests": []}
    try:
        t = time.perf_counter()
        engine.load()
        result.update(load_seconds=time.perf_counter() - t, after_load=memory())
        for index, label in enumerate(["first", "warm"]):
            phase[0] = label
            boundaries = []
            request_start = time.perf_counter()
            ids = engine.generate_tokens(protocol["timing"]["prompt"], token_callback=lambda *_: boundaries.append(time.perf_counter() - request_start))
            elapsed = time.perf_counter() - request_start
            if len(ids) != protocol["timing"]["output_tokens"]:
                raise ValueError("Unexpected output length")
            metrics = engine.metrics.to_dict()
            if CONFIGS[config]["mode"] == "resident" and int(metrics.get("streamed_bytes", 0)) != 0:
                raise AssertionError("Resident comparator used provider payloads")
            result["requests"].append({"request": label, "wall_seconds": elapsed, "token_ids": ids,
                "token_callback_seconds": boundaries, "tokens_per_wall_second": len(ids) / elapsed,
                "memory_after": memory(), "metrics": metrics})
            print(config, replicate, label, round(elapsed, 3), flush=True)
        result.update(plan=plan_record(engine), final_memory=memory(), complete=True)
    finally:
        stop.set()
        worker.join()
        result["rss_samples"] = samples
        engine.close()
    write_new(output, result)


def run(out):
    protocol = validate_protocol(out)
    jobs = [["quality", "--config", name] for name in protocol["quality_order"]]
    jobs += [["timing", "--config", name, "--replicate", str(i)]
             for i, order in enumerate(protocol["timing_order"]) for name in order]
    for args in jobs:
        print("Starting", " ".join(args), flush=True)
        log = out / ("run_" + "_".join(args).replace("--", "") + ".log")
        with log.open("x", encoding="utf-8") as f:
            subprocess.run([sys.executable, str(Path(__file__)), *args, "--output-dir", str(out)],
                           cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)
        print("Completed", " ".join(args), flush=True)


def analyze(out):
    import numpy as np
    protocol = validate_protocol(out)
    windows = read(out / "windows.json")
    keys = [(w["dataset"], w["window"]) for w in windows]
    if len(set(keys)) != 6:
        raise ValueError("Unexpected windows")
    for w in windows:
        if len(w["tokens"]) != w["context"] + w["targets"] or hashlib.sha256(np.asarray(w["tokens"], dtype="<i4").tobytes()).hexdigest() != w["token_sha256"]:
            raise ValueError("Window identity mismatch")
    results = {}
    for name in CONFIGS:
        raw = read(out / ("quality_" + name + ".json"))
        if not raw["complete"] or raw["protocol_sha256"] != digest(out / "protocol.json") or raw["windows_sha256"] != digest(out / "windows.json"):
            raise ValueError("Quality record identity mismatch")
        if [(w["dataset"], w["window"]) for w in raw["windows"]] != keys:
            raise ValueError("Window pairing mismatch")
        for spec, w in zip(windows, raw["windows"]):
            if [r["target"] for r in w["rows"]] != spec["tokens"][spec["context"]:]:
                raise ValueError("Target pairing mismatch")
            if abs(statistics.mean(r["nll"] for r in w["rows"]) - w["mean_nll"]) > 1e-12:
                raise ValueError("Loss mean mismatch")
        results[name] = raw
    ref = results["fp16_resident"]["windows"]
    summary = {"protocol_sha256": digest(out / "protocol.json"), "quality": {}, "timing": {},
               "validation": "Runner, window, target and protocol identities checked; every window mean recomputed; all nine timing records complete.",
               "analysis_environment": environment()}
    for name, raw in results.items():
        delta = np.asarray([a["mean_nll"] - b["mean_nll"] for a, b in zip(raw["windows"], ref)])
        rng = np.random.default_rng(SEED)
        boot = delta[rng.integers(0, 6, (5000, 6))].mean(axis=1)
        sources = list(dict.fromkeys(k[0] for k in keys))
        rng = np.random.default_rng(SEED)
        strata = [np.array([i for i, k in enumerate(keys) if k[0] == source]) for source in sources]
        strat = np.stack([delta[ix[rng.integers(0, len(ix), (5000, len(ix))) ]].mean(axis=1) for ix in strata]).mean(axis=0)
        pairs = [(a, b) for wa, wb in zip(raw["windows"], ref) for a, b in zip(wa["rows"], wb["rows"])]
        summary["quality"][name] = {
            "mean_nll": statistics.mean(w["mean_nll"] for w in raw["windows"]),
            "delta_nll": float(delta.mean()), "conditional_perplexity_ratio": float(np.exp(delta.mean())),
            "window_deltas": delta.tolist(), "ordinary_bootstrap_95": np.quantile(boot, [.025, .975]).tolist(),
            "source_stratified_bootstrap_95": np.quantile(strat, [.025, .975]).tolist(),
            "source_delta_nll": {s: float(delta[[k[0] == s for k in keys]].mean()) for s in sources},
            "targets": len(pairs), "top1_agreement": statistics.mean(a["top1"] == b["top1"] for a, b in pairs),
            "mean_top10_overlap": statistics.mean(len(set(a["top10"]) & set(b["top10"])) / 10 for a, b in pairs),
        }
        trials = [read(out / f"timing_{i}_{name}.json") for i in range(3)]
        for i, t in enumerate(trials):
            if not t["complete"] or t["protocol_sha256"] != summary["protocol_sha256"] or t["replicate"] != i or t["config"] != name:
                raise ValueError("Timing identity mismatch")
            if [r["request"] for r in t["requests"]] != ["first", "warm"] or any(len(r["token_ids"]) != 16 for r in t["requests"]):
                raise ValueError("Timing workload mismatch")
            if t["baseline"]["rss"] <= 0 or not t["rss_samples"]:
                raise ValueError("Missing RSS evidence")
        median_range = lambda xs: {"median": statistics.median(xs), "min": min(xs), "max": max(xs), "values": xs}
        summary["timing"][name] = {"load_seconds": median_range([t["load_seconds"] for t in trials]),
            "peak_process_rss_bytes": median_range([t["final_memory"]["peak_rss"] for t in trials]),
            "baseline_rss_bytes": median_range([t["baseline"]["rss"] for t in trials]),
            "first_wall_seconds": median_range([t["requests"][0]["wall_seconds"] for t in trials]),
            "warm_wall_seconds": median_range([t["requests"][1]["wall_seconds"] for t in trials]),
            "warm_tokens_per_second": median_range([t["requests"][1]["tokens_per_wall_second"] for t in trials]),
            "within_process_repeat_tokens_exact": all(t["requests"][0]["token_ids"] == t["requests"][1]["token_ids"] for t in trials),
        }
    payloads = {"fp16_resident": BASE + "-FP16.bin", "g32_streaming": PACK + "/weights.bin", "q4k_resident": BASE + "-Q4_K.bin"}
    summary["active_weight_payload_bytes"] = {n: protocol["identity"][p]["bytes"] for n, p in payloads.items()}
    base_bytes = summary["active_weight_payload_bytes"]["fp16_resident"]
    summary["active_payload_reduction_fraction"] = {n: 1 - b / base_bytes for n, b in summary["active_weight_payload_bytes"].items()}
    write_new(out / "analysis.json", summary)
    write_new(out / "evidence_hashes.json", {p.name: digest(p) for p in sorted(out.glob("*.json")) if ".partial." not in p.name})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "run", "quality", "timing", "analyze"])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--config", choices=list(CONFIGS))
    parser.add_argument("--replicate", type=int, default=0)
    args = parser.parse_args()
    controlled_env()
    if args.command in {"quality", "timing"} and args.config is None:
        parser.error("--config is required")
    if args.command == "prepare":
        prepare(args.output_dir)
    elif args.command == "run":
        run(args.output_dir)
    elif args.command == "quality":
        quality(args.output_dir, args.config)
    elif args.command == "timing":
        timing(args.output_dir, args.config, args.replicate)
    else:
        analyze(args.output_dir)
