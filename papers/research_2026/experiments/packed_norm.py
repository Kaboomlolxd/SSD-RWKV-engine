"""Paired whole-pack experiment. See the evidence README for the command sequence."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import struct
import subprocess
import sys
import time

import practical_deployment as prior

ROOT = prior.ROOT
HISTORY = prior.DEFAULT_OUT
POLICIES = ("legacy", "preserve_norm")
GATES = {"minimum_top_k_overlap": {"min": 0.8}, "maximum_kl": {"max": 0.05},
         "maximum_state_relative_l2": {"max": 0.1}}
PROMPTS = ["Hello", "The future of storage is", "Once upon a time"]
digest, read, write = prior.digest, prior.read, prior.write_new


def identity(path):
    return {"sha256": digest(path), "bytes": path.stat().st_size}


def code_tree(folder):
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(folder.rglob("*.py"))}


def prepare(out, packs):
    """Bind artifacts and compare individual records, independent of the packer's selector."""
    import torch
    frozen = read(HISTORY / "evidence_hashes.json")
    for f in ("protocol.json", "windows.json", "quality_fp16_resident.json",
              "quality_q4k_resident.json", "quality_g32_streaming.json"):
        if digest(HISTORY / f) != frozen[f]:
            raise ValueError("Historical input mismatch: " + f)
    old = read(HISTORY / "protocol.json")
    input_names = [prior.BASE + ".pth", prior.BASE + "-FP16.bin", "backends/rwkvcpp_ref/build/bin/librwkv.dll"]
    for f in input_names:
        if identity(ROOT / f) != old["identity"][f]:
            raise ValueError("Model or native library changed: " + f)
    source = torch.load(ROOT / input_names[0], weights_only=True, map_location="cpu", mmap=True)
    expected = {"ln_out." + suffix for suffix in ("weight", "bias")}
    for i in range(32):
        for n in ((["ln0"] if i == 0 else []) + ["ln1", "ln2", "att.ln_x"]):
            expected.update(f"blocks.{i}.{n}.{s}" for s in ("weight", "bias"))
    manifests = [read(packs / p / "manifest.json") for p in POLICIES]
    if any(m["meta"]["checkpoint_sha256"] != old["identity"][input_names[0]]["sha256"] for m in manifests):
        raise ValueError("Pack source mismatch")
    names = [[e["name"] for e in m["tensors"]] for m in manifests]
    if names[0] != names[1] or len(names[0]) != len(source) or set(names[0]) != set(source) or not expected <= set(source):
        raise ValueError("Incomplete or different tensor inventory")
    blobs = [packs / p / "weights.bin" for p in POLICIES]
    with blobs[0].open("rb") as a, blobs[1].open("rb") as b:
        for ea, eb in zip(*(m["tensors"] for m in manifests)):
            name = ea["name"]
            if any(ea[k] != eb[k] for k in ("name", "shape", "dtype", "residency", "layer_id", "alignment")):
                raise ValueError(name)
            if ea["dequant"] != "scale_u8_grouped" or eb["dequant"] != ("none" if name in expected else ea["dequant"]):
                raise ValueError("Unexpected codec: " + name)
            a.seek(ea["offset"]); b.seek(eb["offset"])
            if a.read(8) != struct.pack("<4sI", b"SG8\x01", 32):
                raise ValueError("Unexpected group size: " + name)
            if name in expected:
                t = source[name].contiguous()
                if str(t.dtype) != "torch.bfloat16" or b.read(eb["length"]) != t.view(torch.uint16).numpy().tobytes():
                    raise ValueError("Wrong dense normalization bytes: " + name)
            else:
                if ea["length"] != eb["length"]:
                    raise ValueError(name)
                a.seek(ea["offset"])
                for pos in range(0, ea["length"], 1 << 20):
                    size = min(1 << 20, ea["length"] - pos)
                    x, y = a.read(size), b.read(size)
                    if len(x) != size or x != y:
                        raise ValueError("Different non-normalization bytes: " + name)
    artifacts = {}
    for policy, m, blob in zip(POLICIES, manifests, blobs):
        ids = {f: identity(packs / policy / f) for f in ("manifest.json", "meta.json", "weights.bin")}
        if ids["weights.bin"]["sha256"] != m["meta"]["weights_sha256"]:
            raise ValueError("Pack digest mismatch")
        artifacts[policy] = {"precertificate_artifacts": ids,
            "record_bytes": sum(e["length"] for e in m["tensors"]),
            "norm_record_bytes": sum(e["length"] for e in m["tensors"] if e["name"] in expected),
            "padding_bytes": blob.stat().st_size - sum(e["length"] for e in m["tensors"])}
    code = code_tree(ROOT / "rwkv_ssd") | code_tree(ROOT / "backends/rwkvcpp_ref/python")
    for p in (Path(__file__), Path(prior.__file__), ROOT / "bench/bench_rwkvcpp_quality.py"):
        code[p.resolve().relative_to(ROOT).as_posix()] = digest(p)
    write(out / "protocol.json", {
        "status": "Frozen after building/inspecting packs and before any candidate inference. Historical scores were known.",
        "question": "Does preserving the affine normalization tensors change NLL in an otherwise uniform complete g32 RWKV-7 2.9B pack?",
        "policy": "legacy: every record SG8/g32; preserve_norm: same except BF16 ln0/ln1/ln2/att.ln_x/ln_out weights and biases. Includes output normalization, outside the earlier block-only intervention.",
        "count": len(source), "norm_count": len(expected), "artifact": artifacts,
        "historical_inputs": {f: frozen[f] for f in ("windows.json", "protocol.json", "quality_fp16_resident.json", "quality_q4k_resident.json", "quality_g32_streaming.json")},
        "native_inputs": {f: old["identity"][f] for f in input_names}, "code": code,
        "order": list(POLICIES), "quality": "Same six previously scored 64+64 windows. Reset state per window. Primary: equal-window mean NLL(preserve_norm) minus NLL(legacy). Descriptive 5000 within-source paired window bootstrap (seed 20261124). Secondary: differences from recorded FP16/Q4_K/default pack at identical target IDs.",
        "qualification": {"prompts": PROMPTS, "consumed_greedy_tokens_per_prompt": 8, "top_k": 10, "gates": GATES,
            "rule": "Measure both packs, including failures, in isolated diagnostic quality processes. A passing short gate permits scoped certificate issuance. Only certified packs enter ordinary end-to-end generation; never relax thresholds or substitute another pack."},
        "requests": {"prompt": old["timing"]["prompt"], "tokens": 16, "fresh_process_orders": [list(POLICIES), list(reversed(POLICIES)), list(POLICIES)],
            "boundary": "After a sequential read of required files and model load: first then repeated complete generation. Report all trials and lifetime peak process working set. No timing comparison for an unqualified pack."},
        "engine_config": old["engine_config"], "environment": prior.ENV, "platform": platform.platform(),
        "python": sys.version, "torch": torch.__version__, "git_head": subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT,text=True).strip()})


def bound(out, packs, policy):
    p = read(out / "protocol.json")
    for name, h in p["code"].items():
        if digest(ROOT / name) != h:
            raise ValueError("Frozen source changed: " + name)
    path = packs / policy
    ids = p["artifact"][policy]["precertificate_artifacts"]
    if any(identity(path / f) != ids[f] for f in ("weights.bin", "meta.json")):
        raise ValueError("Pack identity mismatch")
    if not (path / "quality_certificate.json").exists() and identity(path / "manifest.json") != ids["manifest.json"]:
        raise ValueError("Manifest changed before qualification")
    for name in (prior.BASE + "-FP16.bin", "backends/rwkvcpp_ref/build/bin/librwkv.dll"):
        if identity(ROOT / name) != p["native_inputs"][name]:
            raise ValueError("Native input changed: " + name)
    return p, path


def engine_for(path, p):
    from rwkv_ssd.runtime.config import EngineConfig
    from rwkv_ssd.runtime.engine import InferenceEngine
    return InferenceEngine(EngineConfig(pack_dir=path, checkpoint_path=str(ROOT / (prior.BASE + "-FP16.bin")),
        mode="streaming", max_tokens=p["requests"]["tokens"], **p["engine_config"]))


def execute(out, packs, policy, phase, replicate):
    import numpy as np
    import torch
    from rwkv_ssd.runtime.layer_keys import manifest_block_layers
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    p, path = bound(out, packs, policy)
    destination = out / (f"{phase}_{policy}" + (f"_{replicate}" if phase == "request" else "") + ".json")
    if destination.exists():
        raise FileExistsError(destination)
    record = {"policy": policy, "phase": phase, "protocol_sha256": digest(out / "protocol.json"),
              "pack_sha256": p["artifact"][policy]["precertificate_artifacts"]["weights.bin"]["sha256"]}
    if phase == "gate":
        from bench.bench_rwkvcpp_quality import evaluate_rwkvcpp_pack
        from rwkv_ssd.runtime.quality_certificate import issue_quality_certificate
        os.environ["RWKV_ALLOW_UNCERTIFIED_TRINITY"] = "1"  # qualification process only
        report = evaluate_rwkvcpp_pack(ROOT / (prior.BASE + "-FP16.bin"), path, PROMPTS, generation_tokens=8)
        if Path(report["resolved_candidate_pack"]).resolve() != path.resolve() or len(report["prompts"]) != 27:
            raise ValueError("Unexpected qualification trajectory")
        record.update(report=report, diagnostic=True)
        if report["passed"]:
            cert = issue_quality_certificate(path, report["observed"], GATES,
                evidence_scope="Three fixed prompts and 8 reference-greedy tokens per prompt versus resident FP16; 27 distinct trajectory positions, protocol " + record["protocol_sha256"])
            record["certificate"] = read(cert)
        write(destination, record)
        return
    if phase == "quality" and not (path / "quality_certificate.json").exists():
        os.environ["RWKV_ALLOW_UNCERTIFIED_TRINITY"] = "1"  # NLL diagnostic only, never generation
    record["diagnostic_uncertified"] = "RWKV_ALLOW_UNCERTIFIED_TRINITY" in os.environ
    if phase == "request":
        if not read(out / f"gate_{policy}.json")["report"]["passed"] or not (path / "quality_certificate.json").is_file() or record["diagnostic_uncertified"]:
            raise ValueError("No deployable candidate")
        for f in (path / "weights.bin", ROOT / (prior.BASE + "-FP16.bin")):
            with f.open("rb") as stream:
                while stream.read(8 << 20):
                    pass
    started = time.perf_counter()
    with engine_for(path, p) as engine:
        record["load_seconds"] = time.perf_counter() - started
        b = engine.backend
        if engine.config.pack_dir.resolve() != path.resolve() or not b._native_layer_streaming_active() or not b._model.supports_native_u8:
            raise ValueError("Unexpected runtime path")
        if phase == "request":
            record.update(replicate=replicate, requests=[])
            for label in ("first", "repeat"):
                tick = time.perf_counter()
                ids = engine.generate_tokens(p["requests"]["prompt"])
                elapsed = time.perf_counter() - tick
                metrics = engine.metrics.to_dict()
                if len(ids) != p["requests"]["tokens"] or metrics["streamed_bytes"] <= 0:
                    raise ValueError("Incomplete provider-backed request")
                record["requests"].append({"label": label, "seconds": elapsed, "ids": ids,
                    "streamed_bytes": metrics["streamed_bytes"], "memory": prior.memory()})
        else:
            if digest(HISTORY / "windows.json") != p["historical_inputs"]["windows.json"]:
                raise ValueError("Window file changed")
            provider, by_layer = engine._get_or_create_streaming_provider(), engine.manifest.by_layer()
            layers = manifest_block_layers(engine.manifest)
            b._load_layer_global_weights(provider, by_layer)
            record["windows"] = []
            for w in read(HISTORY / "windows.json"):
                ids, c = w["tokens"], w["context"]
                b._layer_reset_state(None)
                logits = b._layer_advance_sequence(ids[:c], provider, by_layer, layers, None)
                rows = []
                for i, target in enumerate(ids[c:]):
                    z = np.asarray(logits, dtype=np.float64)
                    if not np.isfinite(z).all():
                        raise ValueError("Nonfinite logits")
                    lp = z - z.max()
                    rows.append({"target": target, "nll": float(np.log(np.exp(lp).sum()) - lp[target]), "top1": int(z.argmax())})
                    if i + 1 < w["targets"]:
                        logits = b._layer_advance_token(target, provider, by_layer, layers, None)
                record["windows"].append({"dataset": w["dataset"], "window": w["window"], "rows": rows})
                print(policy, w["dataset"], w["window"], flush=True)
        record["plan"] = prior.plan_record(engine)
    write(destination, record)


def analyze(out):
    import numpy as np
    p = read(out / "protocol.json")
    for name, h in p["historical_inputs"].items():
        if digest(HISTORY / name) != h:
            raise ValueError("Historical input mismatch: " + name)
    windows = read(HISTORY / "windows.json")
    if len(windows) != 6 or any(w["targets"] != 64 or w["context"] != 64 for w in windows):
        raise ValueError("Unexpected workload")
    means, raw = {}, {}
    gates, timings = {}, {}
    def load(phase, policy, suffix=""):
        obj = read(out / f"{phase}_{policy}{suffix}.json")
        if (obj["policy"], obj["phase"], obj["protocol_sha256"], obj["pack_sha256"]) != (
                policy, phase, digest(out / "protocol.json"), p["artifact"][policy]["precertificate_artifacts"]["weights.bin"]["sha256"]):
            raise ValueError("Wrong record identity")
        return obj
    for policy in POLICIES:
        gate = load("gate", policy)
        gates[policy] = {"passed": gate["report"]["passed"], "metrics": gate["report"]["observed"]}
        raw[policy] = load("quality", policy)
        if gates[policy]["passed"]:
            trials = [load("request", policy, f"_{i}") for i in range(3)]
            if any(t["replicate"] != i or t["diagnostic_uncertified"] or len(t["requests"]) != 2 or
                   any(len(r["ids"]) != 16 for r in t["requests"]) for i, t in enumerate(trials)):
                raise ValueError("Incomplete timing workload")
            timings[policy] = {"first_s": [t["requests"][0]["seconds"] for t in trials],
                "repeat_s": [t["requests"][1]["seconds"] for t in trials],
                "peak_ws_bytes": [t["requests"][1]["memory"]["peak_rss"] for t in trials]}
    for name in ("fp16_resident", "q4k_resident", "g32_streaming"):
        raw[name] = read(HISTORY / f"quality_{name}.json")
    for name, rec in raw.items():
        m = []
        for w, row in zip(windows, rec["windows"], strict=True):
            if (w["dataset"], w["window"], w["tokens"][w["context"]:]) != (row["dataset"], row["window"], [r["target"] for r in row["rows"]]):
                raise ValueError("Window/target mismatch")
            m.append(statistics.mean(r["nll"] for r in row["rows"]))
        means[name] = np.asarray(m)
    delta = means["preserve_norm"] - means["legacy"]
    rng = np.random.default_rng(20261124)
    groups = [[i for i,w in enumerate(windows) if w["dataset"] == s] for s in dict.fromkeys(w["dataset"] for w in windows)]
    boot = np.mean([delta[rng.choice(g, size=(5000,len(g)))].mean(axis=1) for g in groups], axis=0)
    result = {"protocol_sha256": digest(out / "protocol.json"), "targets_per_policy": 384,
        "mean_nll": {k: float(v.mean()) for k,v in means.items()},
        "delta_to_fp16": {k: float((v-means["fp16_resident"]).mean()) for k,v in means.items()},
        "preserved_minus_uniform": float(delta.mean()), "paired_window_differences": delta.tolist(),
        "source_stratified_conditional_95": np.quantile(boot,[.025,.975]).tolist(),
        "gates": gates, "timings": timings, "artifacts": p["artifact"]}
    write(out / "analysis.json", result)
    write(out / "evidence_hashes.json", {f.name: digest(f) for f in sorted(out.glob("*.json"))})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("prepare", "gate", "quality", "request", "analyze", "run"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--packs", type=Path, default=ROOT / "_local_paper_studies/2026-11-24-packed-norm")
    ap.add_argument("--policy", choices=POLICIES)
    ap.add_argument("--replicate", type=int, default=0)
    args = ap.parse_args()
    prior.controlled_env()
    out, packs = args.out.resolve(), args.packs.resolve()
    if args.phase == "prepare":
        prepare(out, packs)
    elif args.phase == "analyze":
        analyze(out)
    elif args.phase == "run":
        def job(phase, policy, i=0):
            subprocess.run([sys.executable, __file__, phase, "--packs", str(packs), "--out", str(out),
                            "--policy", policy, "--replicate", str(i)], check=True, cwd=ROOT)
        p = read(out / "protocol.json")
        for phase in ("gate", "quality"):
            for policy in p["order"]:
                job(phase, policy)
        for i, order in enumerate(p["requests"]["fresh_process_orders"]):
            for policy in order:
                if read(out / f"gate_{policy}.json")["report"]["passed"]:
                    job("request", policy, i)
        analyze(out)
    elif args.policy is None:
        ap.error("--policy required for this phase")
    else:
        execute(out, packs, args.policy, args.phase, args.replicate)
