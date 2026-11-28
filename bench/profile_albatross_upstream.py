"""Profile the pinned upstream Albatross resident runner on a CUDA host."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
import statistics
import sys
import time
import traceback
from unittest.mock import patch

import torch

from profile_inference import REQUEST, profile_device, python_profile, write
from rwkv_ssd.backends.albatross import _RWKVTokenizer


def marked(fn, name):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        with torch.profiler.record_function(f"rwkv_ssd::upstream_{name}"):
            return fn(*args, **kwargs)

    return wrapped


@torch.inference_mode()
def profile(args):
    if not torch.cuda.is_available():
        raise RuntimeError("The upstream Albatross runner requires a CUDA GPU.")
    sys.path.insert(0, str(args.upstream / "faster3a_2607"))
    import rwkv7_fast_v3a as upstream

    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / f"upstream-{args.wkv}.json"
    vocab = args.upstream / "faster2_251201/reference/rwkv_vocab_v20230424.txt"
    token_ids = _RWKVTokenizer(vocab).encode(args.prompt)
    if not token_ids:
        raise ValueError("The prompt must encode to at least one token.")
    report = {
        "runner": str(Path(upstream.__file__).resolve()),
        "wkv": args.wkv,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "compute_capability": torch.cuda.get_device_capability(),
        "prompt_ids": token_ids,
        "decode_tokens": args.tokens,
        "rows_cutlass": "off",
    }
    upstream.MODEL_PATH = str(args.checkpoint.resolve())
    upstream.ROWS_CUTLASS_MODE = "off"
    started = time.perf_counter()
    upstream.set_wkv_mode(args.wkv)
    report["extension_load_s"] = time.perf_counter() - started
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    model = upstream.RWKV7()
    torch.cuda.synchronize()
    report.update(
        model_load_s=time.perf_counter() - started,
        layers=upstream.L,
        width=upstream.C,
        vocab_size=upstream.V,
        model_allocated_bytes=torch.cuda.memory_allocated(),
        load_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        wkv_state_layout=model.wkv_state_layout,
    )
    prompt = torch.tensor([token_ids], dtype=torch.long)

    def run(*, serial_prefill=False):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline_memory = torch.cuda.memory_allocated()
        started = time.perf_counter()
        with torch.profiler.record_function("rwkv_ssd::upstream_prefill"):
            state = model.zero_state(1)
            if serial_prefill:
                for token in prompt.unbind(dim=1):
                    logits = model.forward(token.reshape(1, 1), state)
            else:
                logits = model.forward(prompt, state)
            torch.cuda.synchronize()
        prefill_ended = time.perf_counter()
        prefill_top = logits.reshape(-1).float()
        ids, latencies_ms = [], []
        with torch.profiler.record_function("rwkv_ssd::upstream_decode"):
            for _ in range(args.tokens):
                token_started = time.perf_counter()
                with torch.profiler.record_function("rwkv_ssd::upstream_greedy_sample"):
                    token_id = int(logits.argmax().item())
                    ids.append(token_id)
                logits = model.forward(torch.tensor([[token_id]], dtype=torch.long), state)
                torch.cuda.synchronize()
                latencies_ms.append((time.perf_counter() - token_started) * 1000.0)
        ended = time.perf_counter()
        final_top = logits.float().reshape(-1)
        return {
            "ids": ids,
            "wall_s": ended - started,
            "prefill_s": prefill_ended - started,
            "decode_s": ended - prefill_ended,
            "per_token_ms": latencies_ms,
            "peak_extra_allocated_bytes": torch.cuda.max_memory_allocated() - baseline_memory,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "prefill_logits_finite": bool(torch.isfinite(prefill_top).all().item()),
            "final_logits_finite": bool(torch.isfinite(final_top).all().item()),
            "prefill_top5_ids": prefill_top.topk(5).indices.tolist(),
            "final_top5_ids": final_top.topk(5).indices.tolist(),
        }

    print("Running upstream eager warmup, baselines and serial-prefill check.", flush=True)
    run()
    report["baseline"] = [run() for _ in range(3)]
    report["median_wall_s"] = statistics.median(row["wall_s"] for row in report["baseline"])
    reference = report["baseline"][0]["ids"]
    report["serial_prefill"] = run(serial_prefill=True)
    report["serial_prefill_ids_match"] = report["serial_prefill"]["ids"] == reference
    report["python"] = python_profile(run)
    report["ids_match_baseline_and_python"] = all(
        row["ids"] == reference for row in [*report["baseline"], report["python"]]
    )
    write(report_path, report)

    print("Capturing upstream host operations, input shapes and CUDA events.", flush=True)
    activity = torch.profiler.ProfilerActivity
    methods = ("embed", "tmix", "cmix", "cmix_from_mixed", "add_ln_cmix_mix", "linear_head_last")
    try:
        if activity.CUDA not in torch.profiler.supported_activities():
            raise RuntimeError("This PyTorch build has no CUDA profiler activity support.")
        with ExitStack() as stack:
            for name in methods:
                original = getattr(upstream.RWKV7, name)
                stack.enter_context(patch.object(upstream.RWKV7, name, marked(original, name)))
            with torch.profiler.profile(activities=[activity.CPU, activity.CUDA], record_shapes=True) as profiler:
                with torch.profiler.record_function(REQUEST):
                    traced = run()
        report["torch_profile"], timeline = profile_device(profiler, "cuda", True, deep=True)
        report["torch_profile"].update(ids=traced["ids"], ids_match=traced["ids"] == reference)
        write(args.output / f"upstream-{args.wkv}.trace.json", {"traceEvents": timeline})
    except Exception:
        report["torch_profile_error"] = traceback.format_exc()
    updated_report = report_path.with_suffix(".tmp")
    write(updated_report, report)
    updated_report.replace(report_path)
    print(f"Report written to {report_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", default="The weather today is")
    parser.add_argument("--tokens", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--wkv", choices=("fp16", "fp32io16"), default="fp16")
    profile(parser.parse_args())


if __name__ == "__main__":
    main()
