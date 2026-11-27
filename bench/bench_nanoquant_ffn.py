"""Run activation-preconditioned NanoQuant LB-ADMM on two RWKV projections."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch

from bench_littlebit_ffn import _activation_scales, run
from rwkv_ssd.runtime.dequant import decode_weight_to_tensor
from rwkv_ssd.runtime.littlebit import LittleBitProjection, fit_projection, packed_factor_bytes, ranks_for_budget
from rwkv_ssd.runtime.nanoquant import fit_nanoquant, nano_rank


def candidate(engine, args):
    started = time.perf_counter()
    activations = _activation_scales(engine, args.block, args.calibration_prompt)
    records, projections = [], []
    for kind in ("key", "value"):
        name = f"blocks.{args.block}.ffn.{kind}.weight"
        entry = next(e for e in engine.scheduler.entries_for_layer(args.block) if e.name == name)
        if entry.numel > 4_000_000:
            raise ValueError("the LB-ADMM probe fits small projections only")
        weight = decode_weight_to_tensor(engine.store.read_bytes(entry), entry, torch.device("cpu"))
        rows, cols = weight.shape
        rank = nano_rank(rows, cols, args.target_bpw * (1 - args.residual_share))
        rms = activations[kind]
        variance = rms.square()
        shrunk = (0.8 * variance + 0.2 * variance.mean()).sqrt()
        path, error = fit_nanoquant(weight, rank, input_scale=shrunk, steps=args.admm_steps)
        size = packed_factor_bytes(rows, cols, rank, latent_scales=False)
        paths = (path,)
        if args.residual_share:
            # Keep the full candidate within the same budget. Add a second path
            # to the rounded error; runtime concatenates the two pairs so the
            # deployed projection still needs only two matrix multiplies.
            residual_budget = args.target_bpw - 8 * size / entry.numel
            residual_rank, _ = ranks_for_budget((rows, cols), residual_budget, residual_fraction=0)
            base = LittleBitProjection.prepare(paths, torch.device("cpu"))
            dense_base = base.output_factor.T @ base.input_factor.T
            correction, _ = fit_projection(weight.float() - dense_base, residual_rank, input_scale=shrunk)
            paths += correction
            size += correction[0].payload_bytes
            fitted = LittleBitProjection.prepare(paths, torch.device("cpu"))
            error = float((weight.float() - fitted.output_factor.T @ fitted.input_factor.T).norm()
                          / weight.float().norm().clamp_min(1e-12))
        projection = LittleBitProjection.prepare(paths, engine.device, dtype=torch.bfloat16)
        projections.append(projection)
        records.append({"name": name, "rank": rank, "ranks": [p.rank for p in paths], "dense_bytes": entry.length,
                        "packed_bytes": size, "bits_per_weight": 8 * size / entry.numel,
                        "resident_factor_bytes": projection.resident_bytes,
                        "relative_frobenius_error": error})
    return {"fit_and_prepare_s": time.perf_counter() - started, "block": args.block,
            "calibration_prompts": args.calibration_prompt, "target_bpw": args.target_bpw,
            "admm_steps": args.admm_steps, "residual_share": args.residual_share,
            "projections": records}, tuple(projections)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "xpu"), default="cpu")
    p.add_argument("--block", type=int, default=5)
    p.add_argument("--prompt", default="The weather today is")
    p.add_argument("--quality-prompt", action="append", default=[])
    p.add_argument("--calibration-prompt", action="append", required=True)
    p.add_argument("--sequence-probe", action="append", default=[], help="Held-out full text for fixed-history checks")
    p.add_argument("--max-tokens", type=int, choices=range(1, 9), default=3)
    p.add_argument("--trials", type=int, choices=range(1, 5), default=2)
    p.add_argument("--target-bpw", type=float, default=0.62)
    p.add_argument("--admm-steps", type=int, default=40)
    p.add_argument("--residual-share", type=float, default=0, help="Optional LittleBit correction share of the same total budget")
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    if args.report.exists() or set(args.calibration_prompt) & {args.prompt, *args.quality_prompt, *args.sequence_probe}:
        p.error("use a fresh report path and disjoint calibration and evaluation prompts")
    if not 0 <= args.residual_share <= 0.5:
        p.error("residual share must be between 0 and 0.5")
    args.factor_dtype = "bf16"
    name = "rwkv_hybrid" if args.residual_share else "nanoquant"
    report = run(args, fit_candidate=candidate, candidate_name=name)
    report["method"] = ("LB-ADMM with activation diagonal and unit output metric"
                        + (" plus budgeted LittleBit residual" if args.residual_share else ""))
    with args.report.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(args.report)


if __name__ == "__main__":
    main()
