"""Profile one full layer encoded in RAM as LUT2; never write a pack or sidecar."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import statistics
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rwkv_ssd.runtime.io_mmap import MmapWeightStore
from rwkv_ssd.runtime.manifest import Manifest
from rwkv_ssd.runtime.trinity_codec import decode_lut2_layer_from_span, encode_trinity_lut2


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pack', type=Path, required=True)
    p.add_argument('--block', type=int, default=5)
    p.add_argument('--device', choices=('cpu', 'xpu'), default='xpu')
    p.add_argument('--samples', type=int, choices=range(3, 11), default=5)
    p.add_argument('--report', type=Path, required=True)
    a = p.parse_args()
    if a.report.exists():
        p.error('use a fresh report path')
    torch.set_num_threads(8)
    dev = torch.device(a.device)
    sync = torch.xpu.synchronize if a.device == 'xpu' else lambda: None
    manifest = Manifest.load(a.pack)
    entries = [e for e in manifest.tensors if e.layer_id == a.block and e.residency == 'streamed']
    if not entries or any(e.dequant != 'none' or e.dtype not in ('bfloat16', 'float16', 'float32')
                          or e.shard_file or e.stripes for e in entries):
        raise ValueError('select one streamed ordinary dense layer')
    raw_layer = bytearray()
    packed_entries = []
    source_bytes = 0
    with MmapWeightStore(manifest.weights_path) as store:
        for e in entries:
            raw = store.read_bytes(e)
            weight = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16 if e.dtype == 'bfloat16'
                                      else torch.float16 if e.dtype == 'float16' else torch.float32).reshape(e.shape)
            blob = encode_trinity_lut2(weight, codebook='kmeans')
            packed_entries.append(replace(e, offset=len(raw_layer), length=len(blob), dequant='trinity_lut2'))
            raw_layer.extend(blob)
            source_bytes += len(raw)

    configs = [
        ('cpu_slab', '0', '0', '262144'),
        ('arc_per_tensor', '1', '0', '0'),
        ('arc_layer_table', '1', '1', '100000000'),
    ] if a.device == 'xpu' else [('cpu_slab', '0', '0', '262144')]
    records = []
    reference = None
    for name, byte_table, layer_table, threshold in configs:
        import os
        os.environ['RWKV_XPU_LUT2_BYTE_TABLE'] = byte_table
        os.environ['RWKV_XPU_LUT2_LAYER_BYTE_TABLE'] = layer_table
        os.environ['RWKV_TRINITY_XPU_MIN_NUMEL'] = threshold
        def run():
            return decode_lut2_layer_from_span(raw_layer, packed_entries, 0, dev, decode_device=dev)
        result = run()
        if reference is None:
            reference = {k: v.cpu() for k, v in result.items()}
        elif any(not torch.equal(reference[k], v.cpu()) for k, v in result.items()):
            raise RuntimeError(f'{name} decoded a different layer')
        sync()
        for _ in range(2):
            del result
            result = run()
            sync()
        samples = []
        for _ in range(a.samples):
            start = time.perf_counter()
            result = run()
            sync()
            samples.append(1e3 * (time.perf_counter() - start))
            del result
        trace_summary = {}
        if dev.type == 'xpu':
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.XPU]) as profiler:
                result = run()
                sync()
            events = profiler.events()
            trace_summary = {
                'memcpy_events': sum(1 for e in events if 'Memcpy M2D' in e.name),
                'host_sync_events': sum(1 for e in events if 'EventHostSynchronize' in e.name),
                'device_active_ms': sum(max(0., e.device_time_total) / 1000 for e in events
                                        if getattr(e, 'device_time_total', 0)),
            }
        records.append({'name': name, 'median_ms': statistics.median(samples),
                        'samples_ms': samples, **trace_summary})
    report = {'scope': 'one full layer encoded in RAM from the existing dense pack; no model pack written',
              'pack': str(a.pack), 'block': a.block, 'device': str(dev), 'tensor_count': len(entries),
              'dense_bytes': source_bytes, 'lut2_bytes': len(raw_layer), 'exact_parity': True,
              'records': records}
    with a.report.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    print(a.report)


if __name__ == '__main__':
    main()
