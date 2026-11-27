"""Counterbalanced native SSD-RWKV and llama.cpp inference comparison."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import random
import re
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[3]
PROMPTS = (
    "Name two differences between temperature and pressure.",
    "The laboratory recorded an unusual reading at dawn. To check it, the team",
    "Describe a practical way to make a scientific result easier to reproduce.",
)
ARMS = ("ssd_bf16", "llama_f16", "llama_q4km")
SEED = 20261125
TOKENIZER = ROOT / "backends/rwkvcpp_ref/python/rwkv_cpp/rwkv_world_tokenizer.py"
VOCAB = ROOT / "backends/rwkvcpp_ref/python/rwkv_cpp/rwkv_vocab_v20230424.txt"
LIB = ROOT / "tmp/native-commit-build/bin/librwkv.dll"
PLAN = ROOT / "papers/research_2026/evidence/2026-11-25-native-plan-small/rwkv7-g1d-0.1b.plan"
PACK = ROOT / "test_model/runtime_pack"
FP16 = ROOT / "tmp/external-rwkv7/inputs/rwkv7-g1d-0.1b-FP16.gguf"
Q4 = ROOT / "tmp/external-rwkv7/inputs/rwkv7-g1d-0.1b-Q4_K_M.gguf"
CLI = ROOT / "tmp/external-rwkv7/bin/llama-cli.exe"
TEMPLATE = ROOT / "tmp/external-rwkv7/identity.jinja"
SETTINGS = {"threads": 4, "max_new_tokens": 4, "greedy": True, "file_cache": "warm", "model_warmup": False}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, data):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def arms_for(round_index):
    options = list(itertools.permutations(ARMS))
    random.Random(SEED).shuffle(options)
    return list(options[(round_index + 2) % len(options)])


def prepare(out):
    import importlib.util
    paths = (Path(__file__), Path(__file__).resolve(), TOKENIZER, VOCAB, LIB, PLAN,
             PACK / "manifest.json", PACK / "meta.json", PACK / "weights.bin", FP16, Q4, CLI, TEMPLATE)
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location("rwkv_world_tokenizer", TOKENIZER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tokenizer = module.WorldTokenizer(VOCAB)
    ids = [tokenizer.encode(prompt) for prompt in PROMPTS]
    if any(not row for row in ids):
        raise ValueError("empty tokenizer output")
    out.mkdir(parents=True, exist_ok=False)
    write(out / "protocol.json", {
        "runner_sha256": sha(Path(__file__)), "platform": platform.platform(), "python": sys.version,
        "seed": SEED, "rounds": [arms_for(i) for i in range(6)], "prompts": list(PROMPTS),
        "token_ids": ids, "settings": SETTINGS,
        "identities": {str(path.resolve()): sha(path) for path in paths},
        "gguf": {"f16_sha256": sha(FP16), "f16_bytes": FP16.stat().st_size,
                 "q4km_sha256": sha(Q4), "q4km_bytes": Q4.stat().st_size,
                 "repository": "shoumenchougou/RWKV7-G1d-0.1B-GGUF", "license": "Apache-2.0"},
        "runtime": {"repository": "ggml-org/llama.cpp", "commit": "ea7229481", "build": "b12728",
                    "official_windows_cpu_x64_asset_sha256": sha(ROOT / "tmp/external-rwkv7/inputs/llama-b12728-bin-win-cpu-x64.zip"),
                    "raw_prompt_chat_template": TEMPLATE.read_text(encoding="utf-8")},
        "scope": "Six balanced arm schedules, three prompts, four generated greedy tokens. One Windows host. "
                 "SSD-RWKV streams the BF16 pack; llama.cpp maps public F16 and Q4_K_M GGUF files. "
                 "Same prompt token IDs verified with llama-tokenize. Fresh process per arm; warm OS file "
                 "cache; model warmup disabled. End-to-end process times are descriptive.",
    })


def child(out, round_index, arm):
    import numpy as np
    protocol = json.loads((out / "protocol.json").read_bytes())
    prompt_index = round_index % len(protocol["prompts"])
    prompt = protocol["prompts"][prompt_index]
    expected_ids = protocol["token_ids"][prompt_index]
    for key in tuple(os.environ):
        if key.startswith("RWKV") or key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ.pop(key, None)
    os.environ.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    started = perf_counter()
    if arm == "ssd_bf16":
        os.environ.update(RWKVCPP_ROOT=str(ROOT / "backends/rwkvcpp_ref"), RWKVCPP_DLL=str(LIB),
                          RWKV_CPU_THREADS="4", RWKV_PROMOTE_FULL_Z="0", RWKVCPP_NATIVE_U8="0",
                          RWKVCPP_NATIVE_U8_PACKED_ONLY="0", RWKVCPP_LAYER_CACHE_BYTES="0")
        from rwkv_ssd.runtime.config import EngineConfig
        from rwkv_ssd.runtime.engine import InferenceEngine
        engine = InferenceEngine(EngineConfig(pack_dir=PACK, checkpoint_path=str(PLAN), mode="streaming",
            backend="rwkvcpp", device="cpu", max_tokens=4, greedy=True, cache_format="none",
            decode_disk_cache="0", prefetch_enabled=False, state_cache=False))
        load_start = perf_counter()
        engine.load()
        load_s = perf_counter() - load_start
        request_start = perf_counter()
        ids = engine.generate_tokens(prompt)
        request_s = perf_counter() - request_start
        row = {"round": round_index, "arm": arm, "prompt_index": prompt_index,
               "prompt_tokens": expected_ids, "tokens": ids, "load_s": load_s, "request_s": request_s,
               "prefill_s": float(engine.metrics.prefill_wall_s),
               "provider_bytes": int(engine.metrics.streamed_bytes),
               "logits_sha256": hashlib.sha256(engine.backend.probe_logits().tobytes()).hexdigest(),
               "state_sha256": hashlib.sha256(engine.backend._state.tobytes()).hexdigest()}
        engine.close()
    else:
        model = FP16 if arm == "llama_f16" else Q4
        arm_log = out / f"round-{round_index}-{arm}.llama.log"
        cmd = [str(CLI), "-m", str(model), "-p", prompt, "-n", "4", "-t", "4", "--temp", "0", "--seed", "1",
               "--simple-io", "--no-display-prompt", "--chat-template-file", str(TEMPLATE), "--verbose-prompt",
               "--no-warmup", "--ignore-eos", "--cache-ram", "0", "-v"]
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, timeout=180)
        elapsed = perf_counter() - started
        raw = result.stdout + result.stderr
        arm_log.write_bytes(raw)
        if result.returncode:
            raise RuntimeError(f"llama.cpp failed: {arm}; inspect {arm_log}")
        decoded = re.findall(rb"slot process_toke: .*?next token:\s*(\d+)", raw)
        prompt_counts = [int(x) for x in re.findall(rb"tokens: text = (\d+), total = \d+", raw)]
        pt = re.search(rb"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens", raw)
        # Match the generation row, not the "prompt eval time" row.
        gt = re.search(rb"(?<!prompt )eval time =\s*([\d.]+) ms /\s*(\d+) tokens", raw)
        if len(decoded) != 4 or not prompt_counts or not pt or not gt:
            raise ValueError(f"could not audit four generated IDs and timings: {arm}; inspect {arm_log}")
        row = {"round": round_index, "arm": arm, "prompt_index": prompt_index,
               "prompt_tokens": expected_ids, "prompt_token_count": prompt_counts[-1],
               "tokens": [int(x) for x in decoded], "process_wall_s": elapsed,
               "prompt_eval_s": float(pt.group(1)) / 1000, "prompt_eval_tokens": int(pt.group(2)),
               "generation_s": float(gt.group(1)) / 1000, "generation_tokens": int(gt.group(2))}
    row["elapsed_s"] = perf_counter() - started
    write(out / f"round-{round_index}-{arm}.json", row)
    print(json.dumps(row, allow_nan=False), flush=True)


def run(out):
    protocol = json.loads((out / "protocol.json").read_bytes())
    if sha(Path(__file__)) != protocol["runner_sha256"]:
        raise ValueError("runner changed after freezing")
    for name, expected in protocol["identities"].items():
        if sha(Path(name)) != expected:
            raise ValueError(f"study input changed: {name}")
    for round_index, order in enumerate(protocol["rounds"]):
        for arm in order:
            destination = out / f"round-{round_index}-{arm}.json"
            if destination.exists():
                raise FileExistsError(destination)
            log = out / f"round-{round_index}-{arm}.driver.log"
            with log.open("xb") as stream:
                result = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "child",
                    "--out", str(out), "--round", str(round_index), "--arm", arm], cwd=ROOT,
                    stdout=stream, stderr=subprocess.STDOUT, timeout=240)
            if result.returncode:
                raise RuntimeError(f"trial failed: {round_index}/{arm}; see {log}")
    print(f"Completed {len(protocol['rounds']) * len(ARMS)} independent model processes.", flush=True)


def audit(out, output):
    import statistics
    protocol = json.loads((out / "protocol.json").read_bytes())
    rows = []
    for round_index, order in enumerate(protocol["rounds"]):
        for arm in order:
            path = out / f"round-{round_index}-{arm}.json"
            raw = json.loads(path.read_bytes())
            driver = (out / f"round-{round_index}-{arm}.driver.log").read_text(encoding="utf-8")
            logged = json.loads(driver)
            if raw != logged or (raw["round"], raw["arm"], raw["prompt_index"]) != (round_index, arm, round_index % len(protocol["prompts"])):
                raise ValueError(f"record mismatch {round_index}/{arm}")
            if raw["prompt_tokens"] != protocol["token_ids"][raw["prompt_index"]]:
                raise ValueError("input token stream changed")
            if raw["tokens"] is None or len(raw["tokens"]) != 4:
                raise ValueError("incomplete generation")
            if arm.startswith("llama_") and raw["prompt_token_count"] != len(raw["prompt_tokens"]):
                raise ValueError("llama.cpp received different prompt token IDs")
            rows.append(raw)
    fields = ("request_s", "process_wall_s", "prefill_s", "prompt_eval_s", "generation_s", "elapsed_s")
    summaries = {}
    for arm in ARMS:
        subset = [r for r in rows if r["arm"] == arm]
        summaries[arm] = {field: {"median": statistics.median(r[field] for r in subset),
                                  "min": min(r[field] for r in subset), "max": max(r[field] for r in subset)}
                          for field in fields if field in subset[0]}
        summaries[arm]["token_exact_vs_ssd_by_round"] = [
            next(r["tokens"] for r in rows if r["round"] == i and r["arm"] == arm)
            == next(r["tokens"] for r in rows if r["round"] == i and r["arm"] == "ssd_bf16")
            for i in range(len(protocol["rounds"]))]
    result = {"protocol_sha256": sha(out / "protocol.json"), "summaries": summaries,
              "all_prompt_ids_equal": True, "all_arms_produced_four_tokens": True,
              "scope": protocol["scope"], "rounds": rows}
    write(output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare"); prep.add_argument("--out", type=Path, required=True)
    execute = sub.add_parser("run"); execute.add_argument("--out", type=Path, required=True)
    trial = sub.add_parser("child"); trial.add_argument("--out", type=Path, required=True)
    trial.add_argument("--round", type=int, required=True); trial.add_argument("--arm", choices=ARMS, required=True)
    check = sub.add_parser("audit"); check.add_argument("--folder", type=Path, required=True); check.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.action == "prepare": prepare(args.out)
    elif args.action == "run": run(args.out)
    elif args.action == "child": child(args.out, args.round, args.arm)
    else: audit(args.folder, args.output)
