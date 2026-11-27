"""Normalization component interventions for the manuscript revision of 12 November.

Prepare the protocol before running candidates. Existing complete records are
never overwritten. This is a numerical study through dense native uploads.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

for name, value in {
    "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "RWKV_CPU_THREADS": "1",
    "RWKV_WARM_DISK_CACHE": "0", "RWKV_DECODE_DISK_CACHE": "0",
}.items():
    os.environ[name] = value

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "papers/research_2026/evidence/2026-11-12"
OLD = ROOT / "papers/research_2026/evidence/2026-10-30"
SEED = 20261112
POLICIES = [
    "native", "all_u8_g128", "u8_dense_norm", "u8_dense_norm_weights",
    "u8_dense_norm_biases", "u8_dense_att_norm", "u8_dense_block_norm",
    "native_norm_fp16", "native_norm_bf16",
]
MODULES = [
    "papers/research_2026/experiments/consolidation_study.py",
    "rwkv_ssd/runtime/pack_codec.py", "rwkv_ssd/runtime/ggml_weight_bridge.py",
    "rwkv_ssd/backends/rwkvcpp.py", "rwkv_ssd/backends/rwkvcpp_core.py",
]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def environment():
    return {
        "date": "2026-11-12", "python": sys.version,
        "platform": platform.platform(), "numpy": np.__version__, "seed": SEED,
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()),
        "script_sha256": digest(__file__),
        "module_sha256": {n: digest(ROOT / n) for n in MODULES if (ROOT / n).is_file()},
    }


def native_tools():
    spec = importlib.util.spec_from_file_location("consolidation", ROOT / MODULES[0])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.torch.set_num_threads(4)
    module.torch.set_num_interop_threads(1)
    return module


def prepare():
    protocol = {
        "status": "Frozen before new candidate scoring, after inspecting earlier studies",
        "question": "Which normalization components account for the all-control grouped-U8 penalty?",
        "primary_contrast": "u8_dense_norm minus all_u8_g128",
        "exploratory_contrasts": "Each partial preservation policy versus all_u8_g128 and u8_dense_norm; FP16/BF16 norm versus native",
        "model": "small", "policies_in_run_order": POLICIES,
        "sources": read(OLD / "protocol.json")["datasets"],
        "windows_per_source": 2, "context": 256, "targets": 512,
        "selection": "Seeded uniform start in each of two equal-width token strata. Reject overlap with the recorded 30 October 0.1B windows. Select before scoring.",
        "uncertainty": "5000 paired window bootstrap resamples, also within fixed source strata; six windows in three source files are descriptive, not population inference",
        "scope": "One previously studied checkpoint and evaluator. New disjoint windows, longer context and scoring horizon. Component treatments are exploratory; no downstream or packed-runtime claims.",
        "environment": environment(),
    }
    write_new(OUT / "normalization_protocol.json", protocol)
    print("Protocol frozen", flush=True)


def selected(name, policy, module):
    is_norm = module.norm(name)
    if policy == "native" or policy.startswith("native_norm_"):
        return False
    if policy == "all_u8_g128":
        return True
    preserved = {
        "u8_dense_norm": is_norm,
        "u8_dense_norm_weights": is_norm and name.endswith(".weight"),
        "u8_dense_norm_biases": is_norm and name.endswith(".bias"),
        "u8_dense_att_norm": ".att.ln_x." in name,
        "u8_dense_block_norm": is_norm and ".att.ln_x." not in name,
    }
    return not preserved[policy]


def apply_policy(ev, policy, module):
    for name, raw in ev.original.items():
        ev.model.set_tensor(name, raw)
    rows = []
    for name, tensor in ev.controls.items():
        treatment = "native"
        payload = ev.original[name]
        stored = len(payload)
        reconstructed = tensor
        if selected(name, policy, module):
            blob = module.encode_scale_u8_grouped(tensor, group_size=128)
            entry = module.TensorEntry(name, 0, "float32", list(tensor.shape), 0, len(blob), 1,
                                       "streamed", dequant="scale_u8_grouped")
            reconstructed = module.decode_scale_u8_grouped_to_tensor(blob, entry, module.torch.device("cpu"))
            payload = ev.payload(name, reconstructed)
            stored, treatment = len(blob), "u8_g128"
        elif policy.startswith("native_norm_") and module.norm(name):
            dtype = module.torch.float16 if policy.endswith("fp16") else module.torch.bfloat16
            reconstructed = tensor.to(dtype).float()
            payload = ev.payload(name, reconstructed)
            stored, treatment = 2 * tensor.numel(), policy.removeprefix("native_norm_")
        ev.model.set_tensor(name, payload)
        error = reconstructed.float() - tensor.float()
        rows.append({"name": name, "treatment": treatment, "encoded_bytes": stored,
                     "changed_native_payload": payload != ev.original[name],
                     "source_rmse": float(error.square().mean().sqrt()),
                     "source_max_abs_error": float(error.abs().max())})
    return {"controls": rows, "control_bytes": sum(r["encoded_bytes"] for r in rows),
            "byte_scope": "U8 blobs include codec headers. Native targets use native allocation bytes. FP16/BF16 rows count hypothetical two-byte payloads with no header. All inference uploads dense native tensors; these counts are not measured process memory or file size."}


def run():
    protocol_path = OUT / "normalization_protocol.json"
    protocol = read(protocol_path)
    if protocol["environment"]["script_sha256"] != digest(__file__):
        raise ValueError("Runner differs from frozen protocol")
    output = OUT / "normalization_components.json"
    if output.exists() or (OUT / "normalization_components.partial.json").exists():
        raise FileExistsError("Preserve the earlier run; use a separately dated protocol")
    module = native_tools()
    ev = module.NumericalEvaluator(protocol["model"])
    prior = read(OLD / "quality_small.json")
    result = {"complete": False, "environment": environment(), "torch": module.torch.__version__,
              "protocol_sha256": digest(protocol_path), "model": prior["model"],
              "checkpoint_sha256": digest(ev.checkpoint), "native_model_sha256": digest(ev.binary),
              "inventory": ev.inventory, "windows": [], "results": []}
    try:
        for key in ["checkpoint_sha256", "native_model_sha256"]:
            if result[key] != prior[key]:
                raise ValueError("Model identity differs from prior experiment")
        ids = ev.backend._encode_fn("A dense control round trip must preserve its native reference.")
        before, before_state = ev.model.eval_sequence_in_chunks(ids, None, None, None, use_numpy=True)
        apply_policy(ev, "native", module)
        after, after_state = ev.model.eval_sequence_in_chunks(ids, None, None, None, use_numpy=True)
        result["roundtrip"] = {"logits_exact": bool(np.array_equal(before, after)),
                               "state_exact": bool(np.array_equal(before_state, after_state))}
        if not all(result["roundtrip"].values()):
            raise AssertionError("Native round trip failed")
        rng = np.random.default_rng(SEED)
        width = protocol["context"] + protocol["targets"]
        for source in protocol["sources"]:
            path = module.TMP / (source["name"] + ".txt")
            if digest(path) != source["sha256"]:
                raise ValueError("Source identity changed")
            ids = ev.backend._encode_fn(path.read_text(encoding="utf-8"))
            old = [w for w in prior["windows"] if w["dataset"] == source["name"]]
            count = protocol["windows_per_source"]
            for index in range(count):
                low = len(ids) * index // count
                high = len(ids) * (index + 1) // count - width
                for attempt in range(10000):
                    start = int(rng.integers(low, high + 1))
                    if not any(start < w["start"] + w["context"] + w["targets"] and w["start"] < start + width for w in old):
                        break
                else:
                    raise ValueError("Cannot select a disjoint window")
                tokens = ids[start:start + width]
                result["windows"].append({"dataset": source["name"], "window": index,
                    "start": start, "context": protocol["context"], "targets": protocol["targets"],
                    "tokens": tokens, "token_sha256": hashlib.sha256(np.asarray(tokens, dtype="<i4").tobytes()).hexdigest()})
        # Persist all selected inputs before candidate evaluation.
        write_new(OUT / "normalization_windows.json", result["windows"])
        for policy in protocol["policies_in_run_order"]:
            accounting = apply_policy(ev, policy, module)
            start = time.perf_counter()
            windows = []
            for window in result["windows"]:
                windows.append(module.score(ev, window))
                print(policy, window["dataset"], window["window"], "NLL", windows[-1]["mean_nll"], flush=True)
            result["results"].append({"policy": policy, **accounting, "windows": windows,
                                      "elapsed_seconds": time.perf_counter() - start})
            partial = OUT / "normalization_components.partial.json"
            partial.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        result["complete"] = True
        write_new(output, result)
        print("Completed", output, flush=True)
    finally:
        ev.backend.close()


def analyze():
    path = OUT / "normalization_components.json"
    raw = read(path)
    protocol = read(OUT / "normalization_protocol.json")
    if not raw["complete"] or raw["protocol_sha256"] != digest(OUT / "normalization_protocol.json"):
        raise ValueError("Incomplete run or protocol mismatch")
    keys = lambda w: (w["dataset"], w["window"])
    specs = {keys(w): w for w in raw["windows"]}
    if len(specs) != 6:
        raise ValueError("Unexpected or duplicated window identities")
    for w in specs.values():
        hashed = hashlib.sha256(np.asarray(w["tokens"], dtype="<i4").tobytes()).hexdigest()
        if hashed != w["token_sha256"] or len(w["tokens"]) != w["context"] + w["targets"]:
            raise ValueError("Token identity mismatch")
    policies = {}
    for treatment in raw["results"]:
        windows = {keys(w): w for w in treatment["windows"]}
        if set(windows) != set(specs) or len(windows) != len(treatment["windows"]):
            raise ValueError("Window pairing mismatch")
        for key, window in windows.items():
            spec = specs[key]
            targets = [r["target"] for r in window["rows"]]
            if targets != spec["tokens"][spec["context"]:]:
                raise ValueError("Target sequence mismatch")
            mean = statistics.mean(r["nll"] for r in window["rows"])
            if abs(mean - window["mean_nll"]) > 1e-12:
                raise ValueError("Recorded window mean mismatch")
        if treatment["control_bytes"] != sum(c["encoded_bytes"] for c in treatment["controls"]):
            raise ValueError("Byte accounting mismatch")
        policies[treatment["policy"]] = windows
    if list(policies) != protocol["policies_in_run_order"]:
        raise ValueError("Missing or unexpected policy")
    order = list(specs)
    sources = list(dict.fromkeys(k[0] for k in order))
    def contrast(candidate, reference):
        delta = np.array([policies[candidate][k]["mean_nll"] - policies[reference][k]["mean_nll"] for k in order])
        rng = np.random.default_rng(SEED)
        boot = delta[rng.integers(0, len(delta), (5000, len(delta)))].mean(axis=1)
        rng = np.random.default_rng(SEED)
        strata = [np.array([i for i, k in enumerate(order) if k[0] == source]) for source in sources]
        stratified = np.stack([delta[ix[rng.integers(0, len(ix), (5000, len(ix))) ]].mean(axis=1) for ix in strata]).mean(axis=0)
        by_source = {s: float(delta[[k[0] == s for k in order]].mean()) for s in sources}
        blocks = []
        for start in range(0, protocol["targets"], 128):
            values = [statistics.mean(a["nll"] - b["nll"] for a, b in zip(
                policies[candidate][k]["rows"][start:start + 128],
                policies[reference][k]["rows"][start:start + 128])) for k in order]
            blocks.append({"target_offset": start, "mean_delta": statistics.mean(values)})
        return {"candidate": candidate, "reference": reference, "mean_delta": float(delta.mean()),
                "window_bootstrap95": np.quantile(boot, [.025, .975]).tolist(),
                "source_stratified_bootstrap95": np.quantile(stratified, [.025, .975]).tolist(),
                "negative_windows": int((delta < 0).sum()), "window_deltas": delta.tolist(),
                "by_source": by_source,
                "leave_one_source_out": {s: float(delta[[k[0] != s for k in order]].mean()) for s in sources},
                "target_blocks": blocks}
    contrasts = [contrast(policy, "native") for policy in policies if policy != "native"]
    contrasts += [contrast(policy, "all_u8_g128") for policy in policies if policy.startswith("u8_")]
    contrasts += [contrast(policy, "u8_dense_norm") for policy in policies if policy.startswith("u8_") and policy != "u8_dense_norm"]
    summary = {"analysis_environment": environment(), "evidence_sha256": digest(path),
               "protocol_sha256": digest(OUT / "normalization_protocol.json"),
               "windows": len(order), "source_files": len(sources), "targets_per_policy": sum(w["targets"] for w in specs.values()),
               "checks": "Window identities, per-target tokens, token hashes, window means, complete policy list and byte sums verified",
               "scope": protocol["scope"], "policies": [], "contrasts": contrasts}
    for treatment in raw["results"]:
        policy = treatment["policy"]
        summary["policies"].append({"policy": policy,
            "mean_nll": statistics.mean(policies[policy][k]["mean_nll"] for k in order),
            "control_bytes": treatment["control_bytes"],
            "changed_native_targets": sum(c["changed_native_payload"] for c in treatment["controls"])})
    write_new(OUT / "normalization_analysis.json", summary)
    print(json.dumps({"policies": summary["policies"], "contrasts": [
        {k: r[k] for k in ["candidate", "reference", "mean_delta", "negative_windows"]} for r in contrasts]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "analyze"])
    globals()[parser.parse_args().action]()
