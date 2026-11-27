"""Stage and GPU profile for LUT2 and packed binary factors, with no pack writes."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import replace
import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from profile_inference import REQUEST, profile_device
from rwkv_ssd.runtime.io_mmap import MmapWeightStore
from rwkv_ssd.runtime.littlebit import LittleBitProjection, PackedLittleBitPath
from rwkv_ssd.runtime.lut_gather_kernel import resolve_lut_kernel
from rwkv_ssd.runtime.manifest import Manifest
from rwkv_ssd.runtime.nanoquant import nano_rank
from rwkv_ssd.runtime.rwkv7_weights import prepare_rwkv7_tensor_for_z
from rwkv_ssd.runtime.tensor_loader import tensor_from_bytes
from rwkv_ssd.runtime.trinity_accel import _upload_lut2_byte_table, _expand_lut2_byte_table
from rwkv_ssd.runtime.trinity_codec import _lut2_inner_view, decode_trinity_lut2_to_tensor, encode_trinity_lut2


def _packed_factors(rows, cols, bpw):
    rank = nano_rank(rows, cols, bpw)
    rng = np.random.default_rng(624)
    gen = torch.Generator().manual_seed(123)
    u = rng.integers(0, 256, (rows * rank + 7) // 8, dtype=np.uint8).tobytes()
    v = rng.integers(0, 256, (cols * rank + 7) // 8, dtype=np.uint8).tobytes()
    return PackedLittleBitPath(rows, cols, rank, u, v, torch.rand(rows, generator=gen).half() * 0.01,
                               torch.rand(cols, generator=gen).half() * 0.01, torch.ones(rank).half())


@torch.inference_mode()
def run(args):
    torch.set_num_threads(8)
    device = torch.device(args.device)
    sync = (lambda: torch.xpu.synchronize(device)) if device.type == 'xpu' else lambda: None
    manifest = Manifest.load(args.pack)
    entry = next(e for e in manifest.tensors if e.name == args.tensor)
    if entry.dtype != 'bfloat16' or entry.dequant != 'none' or entry.length > 64 * 1024**2 or entry.shard_file or entry.stripes:
        raise ValueError('use an unsharded dense BF16 projection of at most 64 MiB')
    with MmapWeightStore(manifest.weights_path) as store:
        raw = store.read_bytearray_span(entry.offset, entry.length)
    dense = tensor_from_bytes(raw, entry, torch.device('cpu'), borrow_writable=True)
    packed = encode_trinity_lut2(dense, codebook='kmeans')
    lut_entry = replace(entry, length=len(packed), dequant='trinity_lut2')
    codebook, indices, _ = _lut2_inner_view(packed, lut_entry)
    inds = np.frombuffer(indices, dtype=np.uint8)
    grouped = encode_trinity_lut2(dense, codebook='groupwise_input_fp16')
    group_entry = replace(entry, length=len(grouped), dequant='trinity_lut2')
    rows, cols = entry.shape
    factor = _packed_factors(rows, cols, args.bpw)
    x = torch.ones((1, cols), device=device, dtype=torch.bfloat16)
    bits = (torch.arange(256)[:, None] >> torch.arange(7, -1, -1)) & 1
    sign_table = bits.mul_(2).sub_(1).to(torch.bfloat16).to(device)
    dtype = x.dtype

    def copy_factors():
        def upload(payload):
            return torch.from_numpy(np.frombuffer(payload, dtype=np.uint8).copy()).to(device)
        return upload(factor.u_bits), upload(factor.v_bits), factor.h.to(device, dtype=dtype), factor.g.to(device, dtype=dtype)

    def expand_factors(u, v, h, g):
        def signs(bytes_t, n):
            return sign_table.index_select(0, bytes_t.to(torch.int32)).flatten()[:n*factor.rank].view(n, factor.rank)
        return LittleBitProjection(signs(v, cols) * g[:, None], (signs(u, rows) * h[:, None]).T.contiguous())

    def calc(case, mode):
        stats = defaultdict(float)
        def stage(name, fn):
            with torch.profiler.record_function('rwkv_ssd::packed_' + name) if mode == 'trace' else nullcontext():
                start = time.perf_counter()
                y = fn()
                if mode == 'split':
                    sync()
                    stats[name] += 1e3 * (time.perf_counter() - start)
                return y
        sync()
        t0 = time.perf_counter()
        with torch.profiler.record_function(REQUEST) if mode == 'trace' else nullcontext():
            if case in ('raw_tiled', 'raw_view'):
                w = stage('upload_raw', lambda: tensor_from_bytes(raw, entry, device, borrow_writable=True))
            elif case == 'lut2_cpu_native':
                w = stage('native_cpu_lut2', lambda: decode_trinity_lut2_to_tensor(packed, lut_entry, device))
            elif case.startswith('grouped'):
                old = os.environ.get('RWKV_XPU_GROUPED_LUT2_INT32')
                os.environ['RWKV_XPU_GROUPED_LUT2_INT32'] = '1' if case == 'grouped_int32' else '0'
                try:
                    w = stage('grouped_decode', lambda: decode_trinity_lut2_to_tensor(grouped, group_entry, device))
                finally:
                    if old is None:
                        os.environ.pop('RWKV_XPU_GROUPED_LUT2_INT32', None)
                    else:
                        os.environ['RWKV_XPU_GROUPED_LUT2_INT32'] = old
                if case == 'grouped_old_layout':
                    w = stage('old_extra_contiguous', w.contiguous)
            elif case.startswith('lut2'):
                table, i = stage('upload_lut2', lambda: _upload_lut2_byte_table(codebook, inds, dtype, device))
                w = stage('expand_lut2', lambda: _expand_lut2_byte_table(table, i, entry.numel, entry.shape))
            else:
                if case == 'factor_cpu':
                    proc = stage('expand_factors_cpu', lambda: LittleBitProjection.prepare((factor,), torch.device('cpu'), dtype=dtype))
                    proc = stage('upload_expanded_factors', lambda: LittleBitProjection(proc.input_factor.to(device), proc.output_factor.to(device)))
                else:
                    data = stage('upload_factor_bits', copy_factors)
                    proc = stage('expand_factors_device', lambda: expand_factors(*data))
                y = stage('factor_matvecs', lambda: proc(x))
            if not case.startswith('factor'):
                w = stage('layout', lambda: prepare_rwkv7_tensor_for_z(entry.name, w,
                          preserve_strides=case in ('raw_view', 'lut2_view', 'lut2_cpu_native'),
                          tile_transpose=device.type == 'xpu'))
                y = stage('dense_matvec', lambda: x @ w)
            sync()
        stats['wall_ms'] = 1e3 * (time.perf_counter() - t0)
        return dict(stats), y.cpu()

    cases = ('raw_tiled', 'lut2_tiled', 'lut2_view', 'grouped_old_layout', 'grouped', 'factor_cpu', 'factor_device')
    if device.type == 'xpu':
        cases = (*cases[:5], 'grouped_int32', *cases[5:])
    else:
        cases = (*cases, 'raw_view', 'lut2_cpu_native')
    timed = {case: {'wall': [], 'synchronized_stages': []} for case in cases}
    outputs = {case: calc(case, 'wall')[1] for case in cases}
    pairs = [('lut2_layout', 'lut2_tiled', 'lut2_view'), ('grouped_layout', 'grouped_old_layout', 'grouped'),
             ('factors', 'factor_cpu', 'factor_device')]
    if device.type == 'xpu':
        pairs.append(('grouped_int32', 'grouped', 'grouped_int32'))
    else:
        pairs.extend((('raw_view', 'raw_tiled', 'raw_view'), ('cpu_lut2_kernel', 'lut2_view', 'lut2_cpu_native')))
    exact = {}
    for label, first, second in pairs:
        exact[label] = torch.equal(outputs[first], outputs[second])
        if not exact[label]:
            torch.testing.assert_close(outputs[first], outputs[second], atol=1e-3, rtol=2e-2, msg=label)
    for sample in range(args.samples):
        for case in cases if sample % 2 == 0 else reversed(cases):
            for mode, key in [('wall', 'wall'), ('split', 'synchronized_stages')]:
                timed[case][key].append(calc(case, mode)[0])
    result = {'scope': 'one real projection for raw/LUT2; synthetic same-shape factor payload; in-RAM inputs, no SSD or fit timing',
              'device': str(device), 'cpu_lut_kernel': resolve_lut_kernel() if device.type == 'cpu' else None,
              'tensor': entry.name, 'shape': entry.shape,
              'bytes': {'raw': len(raw), 'lut2': len(packed), 'grouped': len(grouped), 'factors': factor.payload_bytes - 2 * factor.rank},
              'factor_rank': factor.rank, 'exact_outputs': exact, 'cases': {}}
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == 'xpu':
        activities.append(torch.profiler.ProfilerActivity.XPU)
    for case in cases:
        entry_report = {mode: {key: statistics.median(r[key] for r in samples) for key in samples[0]}
                        for mode, samples in timed[case].items()}
        if args.trace:
            with torch.profiler.profile(activities=activities, record_shapes=True) as prof:
                calc(case, 'trace')
            entry_report['torch_trace'], _ = profile_device(prof, device.type, False, deep=True)
        result['cases'][case] = entry_report
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pack', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--device', choices=('xpu', 'cpu'), default='xpu')
    p.add_argument('--tensor', default='blocks.5.ffn.key.weight')
    p.add_argument('--bpw', type=float, default=0.55)
    p.add_argument('--samples', type=int, choices=range(2, 11), default=5)
    p.add_argument('--trace', action='store_true')
    args = p.parse_args()
    if args.report.exists():
        p.error('use a fresh report path')
    result = run(args)
    with args.report.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(args.report, flush=True)
