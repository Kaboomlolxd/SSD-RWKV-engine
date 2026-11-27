"""Compare packed weight methods on the same RWKV-7 FFN and token histories."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from bench_littlebit_ffn import _activation_scales, _capture
from bench_binary_codebook_ffn import fit as fit_btc, ternary_control
from rwkv_ssd.runtime.config import EngineConfig
from rwkv_ssd.runtime.dequant import decode_weight_to_tensor
from rwkv_ssd.runtime.engine import InferenceEngine
from rwkv_ssd.runtime.littlebit import LittleBitProjection, fit_projection, ranks_for_budget
from rwkv_ssd.runtime.nanoquant import CurvatureSketch, fit_nanoquant, nano_rank
from rwkv_ssd.runtime.pack_codec import encode_scale_u4
from rwkv_ssd.runtime.trinity_codec import encode_trinity_lut2


CALIBRATION = [
    'The city was quiet before dawn, with only delivery trucks passing the bakery.',
    'For each item in the array, look up its key, compare the value, and record the result.',
    'The natural history museum opened a new exhibit on butterflies and tropical plants.',
    'When writing an equation, define the variables before deriving a solution.',
    'Please draft a polite note about the postponed meeting on Friday.',
    'In autumn the leaves changed color, and the hill paths became slippery after rain.',
]
PROMPTS = [
    'The weather today is', 'The capital of Canada is', 'def factorial(n):',
    'A story begins with', 'After spending a week repairing the telescope, Maya finally turned it toward',
    'The following JSON object contains the city and population:',
]
TEXTS = [
    'The river was already high when the first warning arrived. The bridge keeper called the town hall, then walked the length of the bridge to check that nobody was still crossing. When she came back, two firefighters were waiting by the old stone steps with a rope and a lantern.',
    'A logarithm answers a question about an exponent. Given a positive number and a base greater than one, the logarithm tells us which power of the base equals that number. This turns multiplication into addition and gives a useful way to compare quantities that grow at very different rates.',
]
SMALL_CASES = (
    'lut2', 'lut2_grouped', 'lut2_hadamard', 'u4', 'hbllm', 'arb', 'btc', 'littlebit', 'littlebit2',
    'ternary', 'nano:0.35', 'nano:0.45', 'nano:0.55', 'nano:0.62', 'nano:0.67', 'nano:0.8', 'nano:1.0',
    'shaman:0.55', 'shaman:0.67', 'shaman_alloc:0.67',
    'shaman_diag:0.55', 'shaman_diag:0.67',
)
LARGE_CASES = ('lut2', 'lut2_grouped', 'hbllm', 'nano:0.35', 'nano:0.55', 'nano:0.67')


@dataclass(frozen=True)
class DenseProjection:
    matrix: torch.Tensor

    def __call__(self, x):
        return x @ self.matrix

    @property
    def resident_bytes(self):
        return self.matrix.numel() * self.matrix.element_size()


def _dense(w, device):
    return DenseProjection(w.T.contiguous().to(device=device, dtype=torch.bfloat16))


def _haar_or_binary(weight, rms, *, haar):
    """Local Haar/saliency or grouped binary control; reconstruct from signs and metadata."""
    rows, cols = weight.shape
    if cols % 2 or cols >= 32768:
        raise ValueError('expected an even, int16-addressable input width')
    bands = (weight[:, ::2] + weight[:, 1::2], weight[:, ::2] - weight[:, 1::2]) if haar else (weight,)
    if haar:
        # Spend up to 1.10 BPW including metadata. Keep rare salient pairs in FP16.
        room = int((1.10 - 1) * rows * cols / 8) - 8 * rows
        count = max(0, min(cols // 2, room // (4 * rows + 2)))
        score = (weight.square() * rms.square()).sum(0).reshape(-1, 2).sum(1)
        salient = score.topk(count).indices.sort().values.to(torch.int16)
    else:
        salient = torch.empty(0, dtype=torch.int16)
    restore, nbytes = [], 2 * salient.numel()
    for band in bands:
        idx = salient.long()
        remainder = torch.ones(band.shape[1], dtype=torch.bool)
        remainder[idx] = False
        base = band[:, remainder]
        signs = base.ge(base.mean(1, keepdim=True))
        positive = signs.sum(1, keepdim=True)
        upper = (base * signs).sum(1, keepdim=True) / positive.clamp_min(1)
        lower = (base * ~signs).sum(1, keepdim=True) / (base.shape[1] - positive).clamp_min(1)
        upper, lower = upper.half(), lower.half()
        payload = np.packbits(signs.numpy())
        unpacked = torch.from_numpy(np.unpackbits(payload, count=signs.numel()).reshape(signs.shape)).bool()
        exact = band[:, idx].half()
        out = torch.empty_like(band)
        out[:, remainder] = torch.where(unpacked, upper, lower).float()
        out[:, idx] = exact.float()
        restore.append(out)
        nbytes += payload.nbytes + 2 * (upper.numel() + lower.numel() + exact.numel())
    if not haar:
        return restore[0], nbytes
    result = torch.empty_like(weight)
    result[:, ::2] = (restore[0] + restore[1]) * 0.5
    result[:, 1::2] = (restore[0] - restore[1]) * 0.5
    return result, nbytes


def fit_one(method, weight, entry, device, rms, acts, grads, steps, rank_override=None,
            magnitude_iterations=12):
    rows, cols = weight.shape
    rank = None
    if method.startswith(('nano:', 'shaman:', 'shaman_alloc:', 'shaman_diag:')):
        bpw = float(method.split(':')[1])
        rank = rank_override or nano_rank(rows, cols, bpw)
        variance = rms.square()
        scale = (0.8 * variance + 0.2 * variance.mean()).sqrt()
        output_scale = None
        curvature = None
        if method.startswith(('shaman:', 'shaman_alloc:')):
            curvature = (CurvatureSketch.from_samples(acts / scale), CurvatureSketch.from_samples(grads))
        elif method.startswith('shaman_diag:'):
            # ShamAN-style diagonal output curvature: preserve the Jacobian's
            # per-output sensitivity while avoiding a dense low-rank Sylvester
            # solve at every ADMM iteration.
            grad_variance = grads.float().square().mean(0)
            output_scale = (0.8 * grad_variance + 0.2 * grad_variance.mean()).sqrt()
            output_scale.clamp_(min=1e-6)
        packed, error = fit_nanoquant(weight, rank, input_scale=scale,
                                     output_scale=output_scale, steps=steps,
                                     curvature=curvature, max_weights=27_000_000,
                                     magnitude_iterations=magnitude_iterations)
        size = packed.payload_bytes - 2 * rank
        proj = LittleBitProjection.prepare((packed,), device, dtype=torch.bfloat16)
    elif method in ('littlebit', 'littlebit2'):
        rank = ranks_for_budget((rows, cols), 0.55, residual_fraction=0.4)
        packed, error = fit_projection(weight, rank[0], residual_rank=rank[1],
                                       alignment_steps=8 if method == 'littlebit2' else 0)
        size = sum(p.payload_bytes for p in packed)
        proj = LittleBitProjection.prepare(packed, device, dtype=torch.bfloat16)
    elif method == 'btc':
        proj, size, error = fit_btc(weight, device, seed=13, equalize=True, width=10)
    elif method == 'ternary':
        proj, size, error = ternary_control(weight, device)
    else:
        if method in ('hbllm', 'arb'):
            decoded, size = _haar_or_binary(weight, rms, haar=method == 'hbllm')
        else:
            if method == 'u4':
                blob, codec = encode_scale_u4(weight), 'scale_u4'
            else:
                codebook = {'lut2': 'kmeans', 'lut2_grouped': 'groupwise_input_fp16',
                            'lut2_hadamard': 'hadamard_kmeans'}[method]
                blob, codec = encode_trinity_lut2(weight, codebook=codebook), 'trinity_lut2'
            size = len(blob)
            decoded = decode_weight_to_tensor(blob, replace(entry, length=size, dequant=codec), torch.device('cpu'))
        error = float((decoded.float() - weight).norm() / weight.norm().clamp_min(1e-12))
        proj = _dense(decoded, device)
    return proj, dict(bits_per_weight=8 * size / weight.numel(), packed_bytes=size,
                      resident_bytes=proj.resident_bytes, rank=rank, relative_weight_error=error)


def _capture_point(engine, row, *, include_state, block):
    prompt, next_id, count = row
    _capture(engine, prompt)
    scores = engine.backend.probe_logits().float().cpu().log_softmax(dim=-1)
    states = None
    if include_state:
        # Only downstream recurrent matrices are affected by this FFN. Save
        # them on CPU to avoid retaining a state copy in GPU memory per prompt.
        state = engine.backend._model._rwkv_ssd_last_state
        states = [t.float().cpu().clone() for t in state[(block + 1) * 3 + 1::3]]
    return scores, states


def _rows(engine, large):
    result = [(p, None, None) for p in (PROMPTS[:2] if large else PROMPTS)]
    for text in (TEXTS[:1] if large else TEXTS):
        ids, _ = engine.backend.prefill(text)
        for count in ((24,) if large else (8, 24, 48)):
            if len(ids) > count:
                p = engine.backend.decode_text(ids[:count])
                if engine.backend._pipeline.encode(p) == ids[:count]:
                    result.append((p, ids[count], count))
    return result


def score(ref, trial, row):
    p, q = ref[0], trial[0]
    _, next_id, length = row
    result = dict(prefix_tokens=length, kl=float((p.exp() * (p - q)).sum()),
                  top_match=bool(p.argmax() == q.argmax()))
    if next_id is not None:
        result.update(dense_nll=-float(p[next_id]), candidate_nll=-float(q[next_id]))
    if ref[1] is not None:
        pairs = list(zip(ref[1], trial[1], strict=True))
        if pairs:
            ssd = sum(float((a - b).square().sum()) for a, b in pairs)
            norm = sum(float(a.square().sum()) for a, _ in pairs)
            result['downstream_state_error'] = (ssd / max(norm, 1e-30)) ** 0.5
    return result


@torch.no_grad()
def run(args):
    torch.set_num_threads(args.threads)
    cpu = torch.device('cpu')
    config = EngineConfig(pack_dir=args.pack, backend='chatrwkv', device=args.device,
                          strategy=f'{args.device} bf16', mode='streaming', max_tokens=0,
                          cache_format='none', decode_disk_cache='0', prefetch_enabled=False)
    with InferenceEngine(config) as engine:
        manifest, model = engine.manifest, engine.backend._model
        if engine.device.type != args.device or manifest.meta.get('rwkv_version') != 7 or manifest.meta.get('deepembed'):
            raise ValueError('an ordinary RWKV-7 pack on the requested device is required')
        if not 0 <= args.block < len(engine.scheduler.layers):
            raise ValueError(
                f'block {args.block} is out of range for this model '
                f'(valid blocks: 0..{len(engine.scheduler.layers) - 1})'
            )
        provider = engine._get_or_create_streaming_provider(model_z=model.z)
        original = engine.scheduler.layers[args.block]
        names = [f'blocks.{args.block}.ffn.{k}.weight' for k in ('key', 'value')]
        entries = [next(e for e in original if e.name == n) for n in names]
        if any(e.numel > 27_000_000 or e.dequant != 'none' for e in entries):
            raise ValueError('read-only fit is limited to dense projections of at most 27M weights')
        large = entries[0].numel > 4_000_000
        cases = args.cases or (LARGE_CASES if large else SMALL_CASES)
        steps = args.steps or (12 if large else 40)
        calibration = CALIBRATION[:3] if large else CALIBRATION
        samples = {}
        rms = _activation_scales(engine, args.block, calibration, samples=samples)
        acts = [torch.cat(samples[k]) for k in ('key', 'value')]
        weights = [decode_weight_to_tensor(engine.store.read_bytes(e), e, cpu).float() for e in entries]
        generator = torch.Generator().manual_seed(42)
        # Hutchinson probes of the local FFN Jacobian approximate downstream
        # sensitivity. This is not a model-loss Fisher fit.
        gvalue = torch.randn(acts[0].shape[0], weights[1].shape[0], generator=generator)
        gkey = (gvalue @ weights[1]) * (2 * (acts[0] @ weights[0].T).relu())
        grads = (gkey, gvalue)
        rows = _rows(engine, large)
        baseline = [_capture_point(engine, row, include_state=row[1] is not None, block=args.block)
                    for row in rows]
        reduced = [e for e in original if e.name not in names]
        results = []
        for method in cases:
            begin = time.perf_counter()
            ranks = [None, None]
            if method.startswith('shaman_alloc:'):
                # The two transpose-shaped projections have equal bit cost per
                # rank. Transfer rank to the more sensitive local Jacobian.
                rank = nano_rank(*weights[0].shape, float(method.split(':')[1]))
                jump = round(rank * 0.12)
                ranks = [rank + jump, rank - jump] if gkey.square().mean() > gvalue.square().mean() else [rank - jump, rank + jump]
            try:
                candidates = [fit_one(method, w, e, engine.device, rms[k], x, g, steps, rank,
                                      args.magnitude_power_iterations)
                              for w, e, k, x, g, rank in zip(
                                  weights, entries, ('key', 'value'), acts, grads, ranks, strict=True
                              )]
            except ValueError as exc:
                fit_s = time.perf_counter() - begin
                results.append(dict(method=method, fit_s=fit_s, skipped_reason=str(exc)))
                print(method, 'skipped:', str(exc), flush=True)
                continue
            fit_s = time.perf_counter() - begin
            model._rwkv_ssd_littlebit_ffn = {args.block: tuple(pair[0] for pair in candidates)}
            engine.scheduler.layers[args.block] = reduced
            provider._split_read_layers.add(args.block)
            try:
                observed = [score(ref, _capture_point(engine, row, include_state=row[1] is not None,
                                                      block=args.block), row)
                            for ref, row in zip(baseline, rows, strict=True)]
            finally:
                model._rwkv_ssd_littlebit_ffn = {}
                engine.scheduler.layers[args.block] = original
                provider._split_read_layers.discard(args.block)
            results.append(dict(method=method, fit_s=fit_s, projections=[pair[1] for pair in candidates], probes=observed))
            del candidates
            print(method, round(sum(o['kl'] for o in observed) / len(observed), 4), flush=True)
        return dict(pack=str(args.pack), block=args.block, device=str(engine.device), steps=steps,
                    magnitude_power_iterations=args.magnitude_power_iterations,
                    scope='one modified FFN pair; existing pack; resident replacement quality only',
                    manifest_sha256=hashlib.sha256((args.pack / 'manifest.json').read_bytes()).hexdigest(),
                    calibration=calibration,
                    probes=[dict(text=p, next_id=n, prefix_tokens=length) for p, n, length in rows], results=results)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pack', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--block', type=int, default=5)
    p.add_argument('--device', choices=('cpu', 'xpu'), default='xpu')
    p.add_argument('--threads', type=int, choices=range(1, 17), default=8)
    p.add_argument('--steps', type=int, choices=range(1, 81))
    p.add_argument('--magnitude-power-iterations', type=int, choices=range(1, 65), default=12,
                   help='Positive power iterations used by NanoQuant/ShamAN binary-scale projection')
    p.add_argument('--cases', nargs='+', choices=SMALL_CASES)
    args = p.parse_args()
    if args.report.exists():
        p.error('use a new report path')
    result = run(args)
    with args.report.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
