"""Native 2.9B prefill across matched token counts and vocabulary diversity."""
from __future__ import annotations

import argparse
import ctypes as ct
import faulthandler
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from time import perf_counter

import native_row_embedding as base

ROOT = base.ROOT
OUT = ROOT / 'papers/research_2026/evidence/2026-11-25-native-embedding-context'
DENSE_ROWS = ('dense', 'rows')
FORWARD = ('32-repeat', '32-distinct', '256-distinct', '256-repeat')
REVERSE = FORWARD[::-1]
HIGH, LOW = 5 * base.GIB, 3 * base.GIB
CELLS = ((HIGH, 'dense', FORWARD), (HIGH, 'rows', FORWARD), (LOW, 'rows', FORWARD),
         (LOW, 'rows', REVERSE), (HIGH, 'rows', REVERSE), (HIGH, 'dense', REVERSE))
WARM = 'warm'
GENERATE = 2


def inputs():
    pool = random.Random(336019).sample(range(1, 65536), 256)
    out = {WARM: pool[:8]}
    for length in (32, 256):
        out[f'{length}-repeat'] = (pool[:4] * (length // 4))
        out[f'{length}-distinct'] = pool[:length]
    return out


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    paths = [base.PLAN, base.LIB, Path(__file__), Path(base.__file__),
             *(base.PACK / name for name in ('weights.bin', 'manifest.json', 'meta.json', 'quality_certificate.json')),
             *(ROOT / name for name in ('rwkv_ssd/backends/rwkvcpp.py', 'rwkv_ssd/runtime/packed_embedding.py',
                'rwkv_ssd/runtime/weight_provider.py', 'rwkv_ssd/runtime/pack_codec.py',
                'rwkv_ssd/runtime/weight_store.py', 'rwkv_ssd/runtime/engine.py',
                'papers/research_2026/experiments/practical_deployment.py'))]
    base.write(out / 'protocol.json', {
        'question': 'Does embedding selection still fit a lower cap at different context lengths and distinct token counts?',
        'identity': {p.relative_to(ROOT).as_posix(): base.sha(p) for p in paths},
        'host': platform.platform(), 'python': sys.version, 'cells': CELLS, 'inputs': inputs(),
        'generated_tokens': GENERATE, 'environment': base.ENV,
        'method': 'Fresh process per cell. Same mmap pack, native execution, packed head and four configured CPU threads. One 8-token warmup, then four independent controlled token-ID inputs with Engine.generate_tokens and an encoder shim. Same model calls after tokenization. Forward and reverse orders; same prompt order for paired 5 GiB arms. Two row-only traces at 3 GiB. Measure lookup times, native prefill and full request times, peak Job private commit and process working set.',
        'limits': 'Synthetic IDs control length and diversity. This is not a quality or natural-language task, tokenizer benchmark, physical RAM budget, SSD-read test or cross-host latency estimate.',
    })


def child(mode, labels):
    if sys.stdin.readline() != 'go\n':
        raise RuntimeError('memory controller did not release worker')
    api = base.win_api()
    api.SetErrorMode(0x0001 | 0x0002 | 0x8000)
    in_job = base.w.BOOL()
    base.checked(api.IsProcessInJob(api.GetCurrentProcess(), None, ct.byref(in_job)))
    if not in_job.value:
        raise RuntimeError('worker outside capped job')
    faulthandler.enable()
    from practical_deployment import memory
    from rwkv_ssd.runtime.config import EngineConfig
    from rwkv_ssd.runtime.engine import InferenceEngine

    def emit(event, **values):
        print('CONTEXT ' + json.dumps(dict(event=event, **values), allow_nan=False), flush=True)

    tokens = inputs()
    engine = InferenceEngine(EngineConfig(pack_dir=base.PACK, checkpoint_path=str(base.PLAN),
        mode='streaming', backend='rwkvcpp', device='cpu', strategy='cpu fp32', max_tokens=GENERATE,
        greedy=True, cache_format='none', decode_disk_cache='0', prefetch_enabled=False))
    try:
        emit('loading', memory=memory())
        engine.load()
        backend = engine.backend
        if not backend._native_layer_streaming_active():
            raise RuntimeError('expected native streaming')
        emit('loaded', memory=memory())
        backend._encode_fn = lambda label: tokens[label].copy()
        original = backend._layer_embedding_rows
        observations = []

        def lookup(ids):
            start = perf_counter()
            arr = original(ids)
            elapsed = perf_counter() - start
            observations.append(dict(length=len(ids), distinct=len(set(ids)), seconds=elapsed,
                                     bytes_sha256=hashlib.sha256(arr.tobytes()).hexdigest()))
            return arr

        backend._layer_embedding_rows = lookup
        for label in (WARM, *labels):
            observations.clear()
            boundaries = []
            emit('request_start', label=label, memory=memory())
            start = perf_counter()
            selected = engine.generate_tokens(label, token_callback=lambda *_: boundaries.append(perf_counter() - start))
            seconds = perf_counter() - start
            if (backend._layer_packed_embedding is not None) != (mode == 'rows') or backend._layer_packed_head is None:
                raise RuntimeError('unexpected embedding path or vocabulary head')
            if len(selected) != GENERATE or len(boundaries) != GENERATE or len(observations) != GENERATE + 1:
                raise RuntimeError('incomplete request')
            timings = engine.metrics.to_dict()
            emit('request_done', label=label, tokens=selected, lookup=observations, seconds=seconds,
                 token_times=boundaries, prefill_s=timings['prefill_wall_s'],
                 logical_bytes=engine.metrics.streamed_bytes, memory=memory(),
                 logits_sha256=hashlib.sha256(backend._last_logits.tobytes()).hexdigest(),
                 state_sha256=hashlib.sha256(backend._state.tobytes()).hexdigest())
        emit('complete', memory=memory())
    finally:
        engine.close()


def run_cell(out, idx, cap, mode, labels):
    api = base.win_api()
    job = base.checked(api.CreateJobObjectW(None, None))
    port, proc = None, None
    stem = out / f'{idx}-{cap}-{mode}'
    try:
        info = base.Limits()
        info.basic.flags = 0x0200 | 0x2000
        info.job_limit = cap
        base.checked(api.SetInformationJobObject(job, 9, ct.byref(info), ct.sizeof(info)))
        port = base.checked(api.CreateIoCompletionPort(ct.c_void_p(-1), None, 0, 1))
        association = base.Port(1, port)
        base.checked(api.SetInformationJobObject(job, 7, ct.byref(association), ct.sizeof(association)))
        env = {k: v for k, v in os.environ.items() if not k.startswith('RWKV')}
        env.update(base.ENV, RWKVCPP_DLL=str(base.LIB), RWKVCPP_NATIVE_LAYER_PACKED_HEAD='1',
                   RWKVCPP_NATIVE_ROW_EMBEDDING=str(int(mode == 'rows')))
        with stem.with_suffix('.log').open('xb') as log:
            proc = subprocess.Popen([sys.executable, '-u', __file__, 'child', mode, *labels],
                                    stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                                    cwd=ROOT, env=env, creationflags=subprocess.CREATE_NO_WINDOW)
            base.checked(api.AssignProcessToJobObject(job, int(proc._handle)))
            inside = base.w.BOOL()
            base.checked(api.IsProcessInJob(int(proc._handle), job, ct.byref(inside)))
            if not inside.value:
                raise RuntimeError('launcher outside job')
            timed_out = False
            try:
                proc.communicate(b'go\n', timeout=1200)
            except subprocess.TimeoutExpired:
                api.CloseHandle(job)
                job = None
                proc.communicate(timeout=30)
                timed_out = True
        if job:
            base.checked(api.QueryInformationJobObject(job, 9, ct.byref(info), ct.sizeof(info), None))
        messages = []
        while True:
            msg, key, pointer = base.w.DWORD(), ct.c_size_t(), ct.c_void_p()
            if not api.GetQueuedCompletionStatus(port, ct.byref(msg), ct.byref(key), ct.byref(pointer), 0):
                if ct.get_last_error() != 258:
                    raise ct.WinError(ct.get_last_error())
                break
            messages.append({'code': msg.value, 'pid': pointer.value})
        path = stem.with_suffix('.log')
        events = [json.loads(line[8:]) for line in path.read_bytes().splitlines() if line.startswith(b'CONTEXT ')]
        base.write(stem.with_suffix('.json'), dict(index=idx, cap_bytes=info.job_limit, mode=mode,
                   job_peak_bytes=info.peak_job if job else None, log_sha256=base.sha(path),
                   returncode=proc.returncode, timed_out=timed_out, job_messages=messages, events=events))
        print(idx, cap / base.GIB, mode, proc.returncode, info.peak_job / base.GIB,
              [ev['label'] for ev in events if ev['event'] == 'request_done'], flush=True)
    finally:
        if job:
            api.CloseHandle(job)
        if port:
            api.CloseHandle(port)
        if proc is not None:
            proc.wait(timeout=30)


if __name__ == '__main__':
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('action', choices=('prepare', 'run', 'child'))
    arg.add_argument('mode', nargs='?', choices=DENSE_ROWS)
    arg.add_argument('labels', nargs='*')
    arg.add_argument('--out', type=Path, default=OUT)
    opts = arg.parse_args()
    if opts.action == 'prepare':
        prepare(opts.out)
    elif opts.action == 'child':
        child(opts.mode, opts.labels)
    else:
        protocol = json.loads((opts.out / 'protocol.json').read_bytes())
        if protocol['cells'] != json.loads(json.dumps(CELLS)) or protocol['inputs'] != inputs():
            raise ValueError('frozen protocol differs from the executable schedule')
        for name, digest in protocol['identity'].items():
            if base.sha(ROOT / name) != digest:
                raise ValueError(f'changed input: {name}')
        for idx, (cap, mode, labels) in enumerate(CELLS):
            if not (opts.out / f'{idx}-{cap}-{mode}.json').exists():
                run_cell(opts.out, idx, cap, mode, labels)
