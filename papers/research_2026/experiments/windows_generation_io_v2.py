"""Measure matched buffered and direct pack reads during 2.9B native inference."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import native_commit_budget as native
from windows_disk_cache_probe import PhysicalReads

ROOT, PACK, PLAN, LIB = native.ROOT, native.PACK, native.PLAN, native.LIB
OUT = ROOT / 'papers/research_2026/evidence/2026-11-25-generation-io-v2'
ORDER = (('buffered', 'direct'), ('direct', 'buffered'), ('buffered', 'direct'))
PROMPT = 'A researcher should keep an unmodified copy of the original measurements because'
WARM_PROMPT = 'In a laboratory notebook, record'
TOKENS = 5
ENV = dict(native.ENV, RWKVCPP_DLL=str(LIB), RWKVCPP_NATIVE_LAYER_PACKED_HEAD='1')


def prepare(folder, instance):
    folder.mkdir(parents=True, exist_ok=False)
    paths = (Path(__file__), Path(native.__file__), Path(__file__).with_name('windows_disk_cache_probe.py'),
             Path(__file__).with_name('windows_aligned_pack.py'),
             Path(__file__).with_name('check_windows_aligned_pack.py'), LIB, PLAN,
             *(PACK / name for name in ('weights.bin', 'manifest.json', 'meta.json', 'quality_certificate.json')),
             *(ROOT / name for name in ('rwkv_ssd/runtime/engine.py', 'rwkv_ssd/runtime/weight_provider.py',
                'rwkv_ssd/runtime/weight_store.py', 'rwkv_ssd/backends/rwkvcpp.py')))
    native.write(folder / 'protocol.json', {
        'pilot': 'The initial cohort checked the packed head before first generation, which initializes it lazily. It stopped before measured generation in every cell. This cohort checks the head after warmup and after measurement.',
        'question': 'Does complete native generation drive device reads when the Windows file cache is bypassed?',
        'identity': {p.relative_to(ROOT).as_posix(): native.sha(p) for p in paths},
        'host': platform.platform(), 'processor': platform.processor(), 'python': sys.version,
        'counter_instance': instance, 'order': ORDER, 'prompt': PROMPT, 'warm_prompt': WARM_PROMPT,
        'tokens': TOKENS, 'environment': ENV,
        'method': 'Fresh process per cell. Identical pack, native metadata plan, packed head, compute settings and aligned Windows ReadFile adapter. Toggle FILE_FLAG_NO_BUFFERING alone. Warm the complete pack through ordinary sequential reads in each cell, followed by one generation of one token from a distinct prompt with that cell’s provider. Measure idle device activity, then a greedy generation of five tokens from the fixed prompt. Retain all events and the full server log.',
        'checks': 'Same delivered pack bytes, ReadFile calls and token IDs across arms; no switch to a resident path or a different head. Summarize raw device reads during generation and idle periods without subtracting background. A device counter cannot attribute individual bytes or read latency, and bypassing the Windows file cache says nothing about the SSD controller cache.',
    })


def child(mode, instance):
    from unittest.mock import patch
    from rwkv_ssd.runtime.config import EngineConfig
    from rwkv_ssd.runtime import engine as runtime
    from windows_aligned_pack import AlignedPack

    def emit(event, **data):
        print('STORAGE ' + json.dumps(dict(event=event, **data), allow_nan=False), flush=True)

    assert mode in {'buffered', 'direct'}
    weights = PACK / 'weights.bin'

    def reader(path, **kwargs):
        if path.resolve() != weights.resolve() or kwargs.get('hedged'):
            raise ValueError(f'unexpected store in the matched single-file control: {path}')
        return AlignedPack(path, unbuffered=mode == 'direct')

    emit('loading', mode=mode)
    engine = runtime.InferenceEngine(EngineConfig(pack_dir=PACK, checkpoint_path=str(PLAN),
        mode='streaming', backend='rwkvcpp', device='cpu', strategy='cpu fp32', max_tokens=1,
        greedy=True, cache_format='none', decode_disk_cache='0', prefetch_enabled=False))
    physical = PhysicalReads(instance)
    try:
        with patch.object(runtime, 'open_weight_store', reader):
            engine.load()
        store = engine.store
        if not isinstance(store, AlignedPack) or not engine.backend._native_layer_streaming_active():
            raise RuntimeError(f'wrong provider or streaming path: {type(store)}')
        emit('loaded', alignment=store.alignment, weight_file_bytes=store.file_bytes)
        emit('warming_pack')
        buffer = bytearray(2**22)
        with weights.open('rb', buffering=0) as f:
            warmed = sum(iter(lambda: f.readinto(buffer), 0))
        if warmed != store.file_bytes:
            raise RuntimeError('short buffered pack warmup')
        warm = engine.generate_tokens(WARM_PROMPT, greedy=True)
        if engine.backend._layer_packed_head is None:
            raise RuntimeError('warmup fell back to a dense head')
        if len(warm) != 1:
            raise RuntimeError('wrong warmup token count')
        emit('warmup_complete', tokens=warm, pack_bytes=warmed)

        def delta(a, b):
            if any(b[key] < a[key] for key in a):
                raise RuntimeError('counter moved backwards')
            return {key: b[key] - a[key] for key in a}

        idle_start = physical.read()
        idle_epoch = time.perf_counter()
        time.sleep(3)
        idle_end = physical.read()
        emit('idle', seconds=time.perf_counter() - idle_epoch, before=idle_start, after=idle_end,
             delta=delta(idle_start, idle_end))

        engine.config.max_tokens = TOKENS
        counts_before, disk_before = store.counts(), physical.read()
        timer = time.perf_counter
        epoch = timer()
        token_times = []
        tokens = engine.generate_tokens(PROMPT, greedy=True, token_callback=lambda *_: token_times.append(timer() - epoch))
        total = timer() - epoch
        disk_after, counts_after = physical.read(), store.counts()
        if not engine.backend._native_layer_streaming_active() or engine.backend._layer_packed_head is None:
            raise RuntimeError('measurement fell back to another inference path')
        if len(tokens) != TOKENS or len(token_times) != TOKENS:
            raise RuntimeError('incomplete measured generation')
        emit('generation_complete', tokens=tokens, seconds=total, token_times=token_times,
             disk_before=disk_before, disk_after=disk_after, disk_delta=delta(disk_before, disk_after),
             reader_before=counts_before, reader_after=counts_after, reader_delta=delta(counts_before, counts_after),
             logical_provider_bytes=engine.metrics.streamed_bytes)
    finally:
        physical.close()
        engine.close()


def run(folder):
    protocol = json.loads((folder / 'protocol.json').read_bytes())
    for path, digest in protocol['identity'].items():
        if native.sha(ROOT / path) != digest:
            raise ValueError(f'changed input: {path}')
    instance = protocol['counter_instance']
    for rep, order in enumerate(protocol['order']):
        for mode in order:
            stem = folder / f'{rep}-{mode}'
            if stem.with_suffix('.json').exists():
                continue
            env = {key: value for key, value in os.environ.items() if not key.startswith('RWKV')}
            env.update(ENV)
            with stem.with_suffix('.log').open('xb') as log:
                try:
                    proc = subprocess.run([sys.executable, '-u', __file__, 'child', mode, '--counter', instance],
                                          env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=300)
                    code, timed_out = proc.returncode, False
                except subprocess.TimeoutExpired:
                    code, timed_out = None, True
            events = [json.loads(s[8:]) for s in stem.with_suffix('.log').read_text(
                encoding='utf-8', errors='replace').splitlines() if s.startswith('STORAGE ')]
            native.write(stem.with_suffix('.json'), dict(replicate=rep, mode=mode, returncode=code,
                         timed_out=timed_out, events=events, log_sha256=native.sha(stem.with_suffix('.log'))))
            print(rep, mode, code, events[-1]['event'] if events else 'no events', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run', 'child'))
    parser.add_argument('mode', nargs='?')
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--counter', default='0 C:')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.out, args.counter)
    elif args.action == 'run':
        run(args.out)
    else:
        child(args.mode, args.counter)
