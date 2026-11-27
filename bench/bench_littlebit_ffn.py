"""Compare one ordinary RWKV-7 FFN against an SSD-backed dense baseline."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rwkv_ssd.runtime.config import EngineConfig
from rwkv_ssd.runtime.dequant import decode_weight_to_tensor
from rwkv_ssd.runtime.engine import InferenceEngine
from rwkv_ssd.runtime.littlebit import LittleBitProjection, PackedLittleBitPath, fit_projection, ranks_for_budget


MAX_SIDECAR_BYTES = 128 * 1024 * 1024


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--block", type=int, default=5, help="Zero-based block number")
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--residual-rank", type=int, default=16)
    parser.add_argument("--target-bpw", type=float, help="Choose ranks under this payload budget, including FP16 scales")
    parser.add_argument("--alignment-steps", type=int, choices=range(0, 51), default=0,
                        metavar="0..50", help="LittleBit-2 latent alignment iterations (initialization only)")
    parser.add_argument("--device", choices=("cpu", "xpu", "cuda"), default="cpu")
    parser.add_argument("--factor-dtype", choices=("fp32", "bf16"), default="fp32",
                        help="Precision of unpacked factors used for the two matmuls")
    parser.add_argument("--prompt", default="The weather today is")
    parser.add_argument("--quality-prompt", action="append", default=[],
                        help="Additional prompt for next-token logits comparison (repeatable)")
    parser.add_argument("--calibration-prompt", action="append", default=[],
                        help="Fit with a diagonal activation metric from these prompts (RAM only)")
    parser.add_argument("--deterministic", action="store_true", help="Request deterministic Torch operations")
    parser.add_argument("--max-tokens", type=int, default=6)
    parser.add_argument("--trials", type=int, default=2, help="Warm trials per configuration")
    factors = parser.add_mutually_exclusive_group()
    factors.add_argument("--save-factors", type=Path, help="Optional new factor file; no pack is copied")
    factors.add_argument("--load-factors", type=Path, help="Reuse factors for the same block and source weights")
    parser.add_argument("--report", type=Path, help="Optional new JSON results file")
    args = parser.parse_args()
    if args.block < 0 or args.max_tokens < 1 or args.trials < 1:
        parser.error("block must be nonnegative; max-tokens and trials must be positive")
    if args.alignment_steps and (args.load_factors or max(args.rank, args.residual_rank) > 384):
        parser.error("alignment requires a fresh fit and ranks up to 384")
    if args.target_bpw is not None and (args.load_factors or args.rank <= 0 or args.residual_rank < 0):
        parser.error("a target bit budget requires a fresh fit and valid rank proportions")
    return args


def _open_new(path: Path, mode: str):
    return path.open(mode)


def _pack_identity(pack: Path) -> str:
    with (pack / "manifest.json").open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_sidecar(path: Path) -> dict:
    if path.stat().st_size > MAX_SIDECAR_BYTES:
        raise ValueError("LittleBit factor file exceeds the 128 MiB limit")
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("unknown LittleBit factor file format")
    return data


def _decode_path(raw: dict, out_features: int, in_features: int) -> PackedLittleBitPath:
    path = PackedLittleBitPath(**raw)
    if (
        path.out_features != out_features
        or path.in_features != in_features
        or type(path.rank) is not int
        or not 1 <= path.rank <= min(out_features, in_features)
    ):
        raise ValueError("LittleBit dimensions do not match the source projection")
    for bits, count in ((path.u_bits, out_features), (path.v_bits, in_features)):
        if type(bits) is not bytes or len(bits) != (count * path.rank + 7) // 8:
            raise ValueError("invalid LittleBit sign payload")
    for scale, count in ((path.h, out_features), (path.g, in_features), (path.latent, path.rank)):
        if (
            not isinstance(scale, torch.Tensor) or scale.dtype != torch.float16
            or scale.shape != (count,) or not bool(torch.isfinite(scale).all())
        ):
            raise ValueError("invalid LittleBit scale payload")
    return path


def _capture(engine: InferenceEngine, prompt: str) -> dict:
    device = engine.device.type
    sync = getattr(torch, device).synchronize if device in ("xpu", "cuda") else lambda: None
    sync()
    then = time.perf_counter()
    ids = engine.generate_tokens(prompt)
    sync()
    wall = time.perf_counter() - then
    m = engine.metrics
    return {
        "ids": ids,
        "wall_s": wall,
        "prefill_s": m.prefill_wall_s,
        "decode_s": m.decode_wall_s,
        "logical_provider_bytes": m.streamed_bytes,
    }


def _candidate(engine: InferenceEngine, args: argparse.Namespace) -> tuple[dict, tuple]:
    assert engine.manifest and engine.scheduler and engine.store
    suffixes = [f"blocks.{args.block}.ffn.{name}.weight" for name in ("key", "value")]
    entries = {
        entry.name: entry for entry in engine.scheduler.entries_for_layer(args.block)
        if entry.name in suffixes
    }
    if entries.keys() != set(suffixes):
        raise ValueError(f"block {args.block} has no ordinary RWKV-7 FFN weight pair")
    checkpoint = _pack_identity(engine.config.pack_dir)
    calibration = args.calibration_prompt
    if calibration and (args.load_factors or args.save_factors or len(calibration) > 16
                        or any(not 1 <= len(p) <= 256 for p in calibration)
                        or len(set(calibration)) != len(calibration)
                        or set(calibration) & {args.prompt, *args.quality_prompt}):
        raise ValueError("use up to 16 distinct short calibration prompts, disjoint from evaluation, without a sidecar")
    scales = _activation_scales(engine, args.block, calibration) if calibration else {}
    previous = _read_sidecar(args.load_factors) if args.load_factors else None
    if previous is not None and (
        previous.get("manifest_sha256") != checkpoint
        or previous.get("block") != args.block
    ):
        raise ValueError("LittleBit factor file is for a different pack or block")
    records = []
    prepared = []
    started = time.perf_counter()
    for name in suffixes:
        entry = entries[name]
        raw = engine.store.read_bytes(entry)
        digest = hashlib.sha256(raw).hexdigest()
        if previous is not None:
            prior = next((item for item in previous["projections"] if item["name"] == name), None)
            if prior is None or prior["source_sha256"] != digest or not 1 <= len(prior["paths"]) <= 2:
                raise ValueError(f"LittleBit factors do not match {name}")
            paths = tuple(_decode_path(p, *entry.shape) for p in prior["paths"])
            error = float(prior["relative_frobenius_error"])
        else:
            weight = decode_weight_to_tensor(raw, entry, torch.device("cpu"))
            rank, residual_rank = args.rank, args.residual_rank
            if args.target_bpw is not None:
                rank, residual_rank = ranks_for_budget(
                    tuple(weight.shape), args.target_bpw,
                    residual_fraction=residual_rank / (rank + residual_rank),
                )
            paths, error = fit_projection(weight, rank, residual_rank=residual_rank,
                                          input_scale=scales.get(name.rsplit('.', 2)[-2]),
                                          alignment_steps=args.alignment_steps)
            del weight
        del raw
        packed_bytes = sum(path.payload_bytes for path in paths)
        projection = LittleBitProjection.prepare(
            paths, engine.device, dtype=torch.bfloat16 if args.factor_dtype == "bf16" else torch.float32,
        )
        prepared.append(projection)
        records.append({
            "name": name, "source_sha256": digest, "dense_bytes": entry.length,
            "packed_bytes": packed_bytes, "resident_factor_bytes": projection.resident_bytes,
            "bits_per_weight": 8 * packed_bytes / entry.numel,
            ("activation_weighted_fit_error" if calibration else "relative_frobenius_error"): error,
            "paths": [asdict(path) for path in paths],
        })
    result = {
        "version": 1, "block": args.block, "manifest_sha256": checkpoint,
        "fit_and_prepare_s": time.perf_counter() - started, "projections": records,
        "calibration_prompt_count": len(calibration),
        "calibration_prompts": calibration,
        "alignment_steps": (previous.get("alignment_steps", 0) if previous else args.alignment_steps),
        "target_bpw": args.target_bpw,
    }
    if args.save_factors:
        # The default Torch pickle format encodes bytes through Latin-1
        # text; a sign byte can occupy two bytes in the serialized archive.
        if 2 * sum(record["packed_bytes"] for record in records) + 65536 > MAX_SIDECAR_BYTES:
            raise ValueError("the packed factor file would exceed 128 MiB")
        with _open_new(args.save_factors, "xb") as stream:
            torch.save(result, stream)
        result["saved_factor_file_bytes"] = args.save_factors.stat().st_size
    return result, tuple(prepared)


def _activation_scales(engine, block, prompts, *, samples=None):
    """Collect channel-mix inputs from the dense sequence path in this process."""
    import rwkv.model as kernels

    original = kernels.RWKV_x070_CMix_seq
    z = engine.backend._model.z
    energy = {}

    def collect(x, prior, mix, key, value, *extra):
        result = original(x, prior, mix, key, value, *extra)
        if z.get(f"blocks.{block}.ffn.x_k") is mix:
            shifted = torch.cat((prior.unsqueeze(0), x[:-1]), dim=0)
            inputs = x + (shifted - x) * mix
            hidden = torch.relu(inputs @ key).square()
            for name, activation in (("key", inputs), ("value", hidden)):
                grams = activation.float().square().sum(0).cpu()
                energy[name] = energy[name] + grams if name in energy else grams
                if samples is not None:
                    samples.setdefault(name, []).append(activation.float().cpu())
        return result

    saved = engine.config.max_tokens
    try:
        engine.config.max_tokens = 0
        with patch.object(kernels, "RWKV_x070_CMix_seq", collect), torch.no_grad():
            for prompt in prompts:
                _capture(engine, prompt)
    finally:
        engine.config.max_tokens = saved
    if set(energy) != {"key", "value"}:
        raise ValueError("no dense FFN activations were observed for calibration")
    result = {}
    for name, grams in energy.items():
        rms = grams.sqrt()
        result[name] = (rms / rms.mean().clamp_min(1e-8)).clamp(0.25, 4)
    return result


def _sequence_probes(engine, configure, texts):
    """Measure a few fixed histories from held-out text, without sampling drift."""
    rows = []
    for text in texts:
        ids, _ = engine.backend.prefill(text)
        for length in (8, 24, 48):
            if len(ids) <= length:
                continue
            prefix = engine.backend.decode_text(ids[:length])
            if engine.backend._pipeline.encode(prefix) != ids[:length]:
                continue
            logits, states = [], []
            for factored in (False, True):
                configure(factored)
                _capture(engine, prefix)
                logits.append(engine.backend.probe_logits().float().cpu().log_softmax(dim=-1))
                state = engine.backend.get_recurrent_state()
                states.append([t.float().cpu() for t in state.rwkv7_state])
            dense, compressed = logits
            # RWKV-7 keeps [TMix previous input, recurrent matrix, CMix previous input] per layer.
            old, new = (s[1::3] for s in states)
            ssd = sum(float((a - b).square().sum()) for a, b in zip(old, new, strict=True))
            norm = sum(float(a.square().sum()) for a in old)
            nxt = ids[length]
            rows.append({"prefix_tokens": length, "next_token": nxt,
                         "dense_nll": -float(dense[nxt]), "candidate_nll": -float(compressed[nxt]),
                         "kl": float((dense.exp() * (dense - compressed)).sum()),
                         "relative_recurrent_matrix_error": (ssd / max(norm, 1e-30)) ** 0.5})
    if texts and not rows:
        raise ValueError("provide a longer sequence probe with at least nine round-trippable tokens")
    return rows


def run(args: argparse.Namespace, *, fit_candidate=_candidate, candidate_name: str = "littlebit") -> dict:
    config = EngineConfig(
        pack_dir=args.pack, backend="chatrwkv", device=args.device,
        strategy=f"{args.device} bf16", mode="streaming", max_tokens=args.max_tokens,
        cache_format="none", decode_disk_cache="0", prefetch_enabled=False,
    )
    with InferenceEngine(config) as engine:
        assert engine.manifest and engine.scheduler
        manifest = engine.manifest
        if engine.device.type != args.device:
            raise ValueError(f"{args.device} is not available for model compute")
        if (
            manifest.meta.get("rwkv_version") != 7 or manifest.meta.get("deepembed")
            or manifest.is_sharded() or manifest.meta.get("weights_compression", "none") != "none"
            or any(entry.dequant != "none" for entry in manifest.tensors)
        ):
            raise ValueError("the LittleBit probe requires an unsharded dense ordinary RWKV-7 pack")
        if config.mode != "streaming" or config.warm_z or config.stream_layer_cache or config.ngram_weight_cache:
            raise ValueError("turn off cached and promoted layer presets for this strict streaming probe")
        details, prepared = fit_candidate(engine, args)
        model = engine.backend._model
        provider = engine._get_or_create_streaming_provider(model_z=model.z)
        original = engine.scheduler.layers[args.block]
        omitted = {item["name"] for item in details["projections"]}
        reduced = [entry for entry in original if entry.name not in omitted]

        def configure(factored: bool) -> None:
            model._rwkv_ssd_littlebit_ffn = {args.block: prepared} if factored else {}
            engine.scheduler.layers[args.block] = reduced if factored else original
            if factored:
                provider._split_read_layers.add(args.block)
            else:
                provider._split_read_layers.discard(args.block)

        # Compare equally conditioned next-token distributions before any
        # differences in generated tokens can change the model's context.
        config.max_tokens = 0
        quality = []
        for prompt in (args.prompt, *args.quality_prompt):
            probe = []
            for factored in (False, True):
                configure(factored)
                _capture(engine, prompt)
                probe.append(engine.backend.probe_logits().float().cpu())
            dense_log, small_log = (value.log_softmax(dim=-1) for value in probe)
            kl = float((dense_log.exp() * (dense_log - small_log)).sum())
            top10 = set(probe[0].topk(10).indices.tolist()) & set(probe[1].topk(10).indices.tolist())
            quality.append({"prompt": prompt, f"kl_dense_to_{candidate_name}": kl,
                            "top10_overlap": len(top10) / 10,
                            "argmax_equal": bool(probe[0].argmax() == probe[1].argmax())})
        sequence_texts = getattr(args, "sequence_probe", ())
        sequences = _sequence_probes(engine, configure, sequence_texts)
        config.max_tokens = args.max_tokens
        by_mode: dict[str, list[dict]] = {"dense": [], candidate_name: []}
        for trial in range(args.trials + 1):
            for factored in ((False, True) if trial % 2 == 0 else (True, False)):
                configure(factored)
                row = _capture(engine, args.prompt)
                if trial:
                    by_mode[candidate_name if factored else "dense"].append(row)
        configure(False)
        for record in details["projections"]:
            if "paths" in record:
                record["ranks"] = [path["rank"] for path in record.pop("paths")]
        return {
            "pack": str(config.pack_dir), "device": str(engine.device),
            "torch": torch.__version__, "prompt": args.prompt, "max_tokens": args.max_tokens,
            "fitting": details, "factor_dtype": args.factor_dtype,
            "same_prompt": quality[0], "quality_prompts": quality,
            "sequence_probe_texts": list(sequence_texts), "fixed_history_probes": sequences,
            "greedy_ids_equal": all(d["ids"] == l["ids"] for d, l in zip(by_mode["dense"], by_mode[candidate_name])),
            "logical_provider_bytes_saved": [
                d["logical_provider_bytes"] - l["logical_provider_bytes"]
                for d, l in zip(by_mode["dense"], by_mode[candidate_name])
            ],
            "median_decode_tok_s": {
                name: statistics.median(len(row["ids"]) / row["decode_s"] for row in rows)
                for name, rows in by_mode.items()
            },
            "trials": by_mode,
        }


if __name__ == "__main__":
    options = arguments()
    if options.deterministic:
        torch.use_deterministic_algorithms(True)
    report = json.dumps(run(options), indent=2, allow_nan=False)
    if options.report:
        with _open_new(options.report, "x") as target:
            target.write(report + "\n")
    print(report)
