"""BTC-LLM-inspired bipolar codebook probe on one RWKV-7 FFN, in RAM only."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import torch

from bench_littlebit_ffn import run
from rwkv_ssd.runtime.dequant import decode_weight_to_tensor


WIDTH = 16
CODEWORDS = 256


@dataclass(frozen=True)
class CodebookProjection:
    codes: torch.Tensor  # group-major byte indices
    signs: torch.Tensor  # [WIDTH, CODEWORDS], expanded once for inference
    column_scale: torch.Tensor
    row_scale: torch.Tensor
    cols: int
    scale_groups: int

    @property
    def resident_bytes(self):
        return sum(t.numel() * t.element_size() for t in (
            self.codes, self.signs, self.column_scale, self.row_scale,
        ))

    def __call__(self, x):
        width = self.signs.shape[0]
        x_scaled = x * self.column_scale
        pad = self.codes.shape[0] * width - self.cols
        if pad:
            x_scaled = torch.nn.functional.pad(x_scaled, (0, pad))
        grouped = x_scaled.reshape(-1, self.codes.shape[0], width)
        dots = grouped @ self.signs
        outputs = []
        # Bound the gather to one token and 256 output channels at a time.
        # This uses codeword dot products directly; there is no dense W.
        for token in dots:
            result = []
            for start in range(0, self.codes.shape[1], 256):
                code = self.codes[:, start : start + 256]
                selected = token.gather(-1, code.long())
                chunks = [part.sum(0) for part in selected.split(self.scale_groups)]
                result.append((torch.stack(chunks) * self.row_scale[:, start : start + 256]).sum(0))
            outputs.append(torch.cat(result))
        return torch.stack(outputs).reshape(*x.shape[:-1], self.codes.shape[1]).to(x.dtype)


@dataclass(frozen=True)
class TernaryControl:
    matrix: torch.Tensor
    scale: torch.Tensor

    @property
    def resident_bytes(self):
        return (self.matrix.numel() + self.scale.numel()) * self.matrix.element_size()

    def __call__(self, x):
        return (x @ self.matrix) * self.scale


@torch.no_grad()
def ternary_control(weight, device):
    weight = weight.float()
    scale = weight.abs().mean().to(torch.bfloat16)
    quantized = (weight / scale.float().clamp_min(1e-8)).round().clamp(-1, 1)
    norm = weight.norm().item()
    error = float((weight - quantized * scale).norm()) / norm if norm else 0.0
    projection = TernaryControl(quantized.T.contiguous().to(device, dtype=torch.bfloat16), scale.to(device))
    return projection, (weight.numel() + 4) // 5 + 2, error


@torch.no_grad()
def fit(weight, device, *, seed, equalize, width=WIDTH, scale_span=0):
    rows, cols = weight.shape
    if weight.numel() > 4_000_000 or width not in (8, 10, 16) or scale_span < 0 or scale_span % width:
        raise ValueError("invalid width/scale span or matrix larger than 4M weights")
    weight = weight.float()
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("non-finite weight")
    if equalize:
        rms = weight.square().mean(dim=0).sqrt()
        scale = (rms / rms.mean().clamp_min(1e-8)).clamp(0.25, 4)
    else:
        scale = torch.ones(cols)
    scale = scale.to(torch.bfloat16).float()
    padded = ((cols + width - 1) // width) * width
    points = torch.nn.functional.pad(weight / scale, (0, padded - cols)).view(-1, width)
    shifts = 1 << torch.arange(width)
    pattern_ids = (points.ge(0) * shifts).sum(dim=1)
    has_table = width != 8
    if not has_table:
        # The eight signs are the byte itself; the complete lookup is implicit.
        book = ((torch.arange(CODEWORDS)[:, None] & shifts) != 0).float().mul_(2).sub_(1)
        codes = pattern_ids
    else:
        counts = torch.bincount(pattern_ids, minlength=1 << width)
        init = counts.argsort(descending=True, stable=True)[:CODEWORDS]
        book = ((init[:, None] & shifts) != 0).float().mul_(2).sub_(1)
        signs = points.ge(0).float().mul_(2).sub_(1)
        codes = torch.empty(len(points), dtype=torch.long)
        for iteration in range(7):
            sums = torch.zeros_like(book)
            for start in range(0, len(points), 4096):
                chunk = signs[start : start + 4096]
                ids = (chunk @ book.T).argmax(dim=1)  # Hamming distance on signs
                codes[start : start + len(ids)] = ids
                if iteration < 6:
                    sums.index_add_(0, ids, chunk)
            if iteration < 6:
                book = torch.where(sums == 0, book, torch.where(sums > 0, 1., -1.))
    reconstructed = book[codes].view(rows, padded)[:, :cols] * scale
    span = scale_span or padded
    gains = []
    for start in range(0, cols, span):
        block = reconstructed[:, start : start + span]
        orig = weight[:, start : start + span]
        gain = ((orig * block).sum(1) / block.square().sum(1).clamp_min(1e-12)).to(torch.bfloat16)
        gains.append(gain)
        block.mul_(gain[:, None])
    row_scale = torch.stack(gains)
    norm = weight.norm().item()
    relative_error = float((weight - reconstructed).norm()) / norm if norm else 0.0
    projection = CodebookProjection(codes.reshape(rows, -1).T.contiguous().byte().to(device),
                                    book.T.contiguous().to(device, dtype=torch.bfloat16),
                                    scale.to(device, dtype=torch.bfloat16), row_scale.to(device), cols, span // width)
    # Size of a potential packed representation; only the indices are
    # currently kept compact at execution time. No sidecar is written.
    packed_bytes = codes.numel() + (CODEWORDS * width // 8 if has_table else 0) + 2 * row_scale.numel() + (2 * cols if equalize else 0)
    return projection, packed_bytes, relative_error


def candidate(engine, args):
    records, projections = [], []
    started = time.perf_counter()
    for kind in ("key", "value"):
        name = f"blocks.{args.block}.ffn.{kind}.weight"
        entry = next(e for e in engine.scheduler.entries_for_layer(args.block) if e.name == name)
        if entry.numel > 4_000_000:
            raise ValueError("the probe fits small projections only")
        weight = decode_weight_to_tensor(engine.store.read_bytes(entry), entry, torch.device("cpu"))
        projection, size, error = (
            ternary_control(weight, engine.device) if args.method == "ternary"
            else fit(weight, engine.device, seed=13, equalize=args.equalize,
                     width=args.width, scale_span=args.scale_span)
        )
        projections.append(projection)
        records.append({"name": name, "dense_bytes": entry.length, "estimated_packed_bytes": size,
                        "bits_per_weight": 8 * size / entry.numel, "resident_bytes": projection.resident_bytes,
                        "relative_frobenius_error": error})
    return {"fit_and_prepare_s": time.perf_counter() - started, "block": args.block,
            "equalize": args.equalize, "width": args.width, "scale_span": args.scale_span,
            "projections": records}, tuple(projections)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "xpu"), default="cpu")
    parser.add_argument("--block", type=int, default=5)
    parser.add_argument("--prompt", default="The weather today is")
    parser.add_argument("--quality-prompt", action="append", default=[])
    parser.add_argument("--max-tokens", type=int, choices=range(1, 9), default=3)
    parser.add_argument("--trials", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--equalize", action="store_true")
    parser.add_argument("--width", type=int, choices=(8, 10, 16), default=16)
    parser.add_argument("--scale-span", type=int, default=0, help="Weights per fitted output scale; 0 uses one per row")
    parser.add_argument("--method", choices=("codebook", "ternary"), default="codebook")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.method == "ternary" and args.equalize:
        parser.error("--equalize is only for the codebook")
    if args.report.exists() or any(len(prompt) > 256 for prompt in (args.prompt, *args.quality_prompt)):
        parser.error("use a fresh report path and prompts up to 256 characters")
    args.factor_dtype = "bf16"
    torch.use_deterministic_algorithms(True)
    report = run(args, fit_candidate=candidate, candidate_name=args.method)
    report["method"] = (
        "absmean ternary rounding, BF16 execution; no training" if args.method == "ternary"
        else "binary pattern clustering or implicit binary byte LUT; no learned transform"
    )
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(args.report)


if __name__ == "__main__":
    main()
