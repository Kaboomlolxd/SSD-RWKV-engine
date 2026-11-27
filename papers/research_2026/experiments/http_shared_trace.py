"""Replay identical staggered HTTP completions under an aggregate Windows Job limit."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import ctypes as ct
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time

import http_worker_scaling as http
import native_commit_budget as budget

ROOT = http.ROOT
OUT = ROOT / 'papers/research_2026/evidence/2026-11-25-http-shared-trace-v2'
CAP = 6 * budget.GIB
MODES = ('serial', 'shared', 'workers4')
ORDERS = (MODES, ('workers4', 'shared', 'serial'), ('shared', 'serial', 'workers4'))
# Adjacent equal-budget requests may batch, but a short request cannot be
# padded to match a longer request. Idle and queued arrivals are intentional.
TRACE = tuple(zip((0, .08, .37, .44, 2.0, 2.15, 2.21, 6.0, 6.10, 8.0, 8.08, 12.5),
                  (8, 8, 5, 5, 8, 5, 5, 8, 8, 5, 5, 8)))
PROMPTS = tuple(http.PROMPTS) + ('In a research lab, why do measurements sometimes disagree?',
          'Write one sentence about a train station after dark.',
          'Explain one reason to preserve an original copy of experimental data.',
          'The purpose of a control group in an experiment is')
ENV = {'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2',
       'RWKV_CPU_THREADS': '2', 'RWKV_WARM_DISK_CACHE': '0', 'RWKV_DECODE_DISK_CACHE': '0',
       'RWKV_STREAM_LAYER_CACHE': '0', 'RWKV_PROMOTE_FULL_Z': '0'}


def prepare(out, repeats):
    out.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), Path(http.__file__), Path(budget.__file__), http.CHECKPOINT,
               *(http.PACK / p for p in ('manifest.json', 'meta.json', 'weights.bin')),
               *(ROOT / p for p in ('app/serve.py', 'app/worker_pool.py', 'app/shared_queue.py',
                 'rwkv_ssd/runtime/engine.py', 'rwkv_ssd/backends/chatrwkv.py',
                 'rwkv_ssd/runtime/weight_provider.py', 'rwkv_ssd/backends/rwkv7_batch.py',
                 'rwkv_ssd/backends/capabilities.py'))]
    budget.write(out / 'protocol.json', {
        'question': 'How do serial, shared and independent-worker policies differ on one staggered HTTP workload?',
        'pilot': 'First cohort stopped after opt-in startup failed due to missing capability advertisement. Same trace, cap and modes; code identity and metric schema updated before rerunning from scratch.',
        'host': platform.platform(), 'python': sys.version, 'cap_bytes': CAP,
        'orders': ORDERS[:repeats], 'rows': [[t, count, prompt] for (t, count), prompt in zip(TRACE, PROMPTS)],
        'identity': {p.relative_to(ROOT).as_posix(): budget.sha(p) for p in sources},
        'policy': {'serial': 'one worker', 'workers4': 'four workers',
                   'shared': 'one engine, FIFO adjacent same-token-budget batches of at most four, 120 ms wait'},
        'scope': 'Same endpoint and pack. Two library threads per engine; four workers can use more aggregate CPU parallelism. Fresh service trees, one warmup wave per cell, uncontrolled file cache. Non-streaming completions, no TTFT comparison.',
        'outcome': 'Completed requests, exact decoded text and usage, last completion wall time, per-request latency and Job peak commit. Request percentiles are descriptive for these traces.',
    })


def completion(base, idx, epoch):
    offset, count = TRACE[idx]
    time.sleep(max(0, epoch + offset - time.perf_counter()))
    start = time.perf_counter()
    row = {'index': idx, 'scheduled_s': offset, 'issued_s': start - epoch, 'expected_tokens': count}
    try:
        body = http.request_json(base + '/v1/completions', method='POST', timeout=240,
                                 payload={'prompt': PROMPTS[idx], 'max_tokens': count,
                                          'greedy': True, 'temperature': 0, 'stream': False})
        row.update(text=body['choices'][0]['text'], usage=body['usage'],
                   metrics={k: v for k, v in body.get('rwkv_ssd_metrics', {}).items()
                            if k in {'streamed_bytes', 'queue_wait_s', 'shared_batch_size',
                                     'shared_batch_id', 'shared_batch_provider_bytes', 'total_wall_s'}})
    except Exception as exc:
        row['error'] = str(exc)
    finish = time.perf_counter()
    return dict(row, complete_s=finish - epoch, latency_s=finish - start)


def run_cell(out, rep, mode):
    api, w = budget.win_api(), budget.w
    job = budget.checked(api.CreateJobObjectW(None, None))
    port = None
    proc = None
    result = {'replicate': rep, 'mode': mode}
    stem = out / f'{rep}-{mode}'
    try:
        info = budget.Limits()
        info.basic.flags = 0x0200 | 0x2000
        info.job_limit = CAP
        budget.checked(api.SetInformationJobObject(job, 9, ct.byref(info), ct.sizeof(info)))
        port = budget.checked(api.CreateIoCompletionPort(ct.c_void_p(-1), None, 0, 1))
        association = budget.Port(1, port)
        budget.checked(api.SetInformationJobObject(job, 7, ct.byref(association), ct.sizeof(association)))
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            server_port = sock.getsockname()[1]
        base = f'http://127.0.0.1:{server_port}'
        workers = 4 if mode == 'workers4' else 1
        args = ['--host', '127.0.0.1', '--port', str(server_port), '--model', str(http.PACK),
                '--checkpoint', str(http.CHECKPOINT), '--backend', 'chatrwkv', '--mode', 'streaming',
                '--workers', str(workers), '--max-queue', '16', '--request-timeout', '220',
                '--max-tokens', '8', '--greedy', '--no-prefetch']
        if mode == 'shared':
            args.extend(['--shared-batch-size', '4', '--shared-batch-wait-ms', '120'])
        env = {k: v for k, v in os.environ.items() if not k.startswith('RWKV')}
        env.update(ENV)
        with stem.with_suffix('.log').open('xb') as log:
            # Keep the bootstrap module importable by Windows spawn. Its
            # guarded main hands off to the production HTTP server.
            proc = subprocess.Popen([sys.executable, '-u', __file__, 'child', *args], cwd=ROOT, env=env,
                                    stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                                    creationflags=subprocess.CREATE_NO_WINDOW)
            budget.checked(api.AssignProcessToJobObject(job, int(proc._handle)))
            inside = w.BOOL()
            budget.checked(api.IsProcessInJob(int(proc._handle), job, ct.byref(inside)))
            if not inside.value:
                raise RuntimeError('server was not assigned to the study job')
            proc.stdin.write(b'go\n')
            proc.stdin.close()
            try:
                started, health = http.wait_ready(base, workers, proc, timeout_s=150)
                result.update(startup_s=started, initial_health=http.public_health(health))
                with cf.ThreadPoolExecutor(max_workers=4) as pool:
                    warm = [pool.submit(http.request_json, base + '/v1/completions', method='POST',
                            payload={'prompt': f'Warmup number {i}.', 'max_tokens': 2, 'greedy': True})
                            for i in range(4)]
                    for future in warm:
                        if future.result()['usage']['completion_tokens'] != 2:
                            raise RuntimeError('unexpected warmup token count')
                with cf.ThreadPoolExecutor(max_workers=len(TRACE)) as pool:
                    epoch = time.perf_counter() + .5
                    tasks = [pool.submit(completion, base, i, epoch) for i in range(len(TRACE))]
                    result['requests'] = [task.result() for task in tasks]
                result['final_health'] = http.public_health(http.request_json(base + '/health'))
            except Exception as exc:
                result['error'] = str(exc)
                result['server_exit_before_cleanup'] = proc.poll()
            budget.checked(api.QueryInformationJobObject(job, 9, ct.byref(info), ct.sizeof(info), None))
            messages = []
            while True:
                msg, key, pointer = w.DWORD(), ct.c_size_t(), ct.c_void_p()
                if not api.GetQueuedCompletionStatus(port, ct.byref(msg), ct.byref(key), ct.byref(pointer), 0):
                    if ct.get_last_error() == 258:
                        break
                    raise ct.WinError(ct.get_last_error())
                messages.append({'code': msg.value, 'pid': pointer.value})
            result.update(job_limit_bytes=info.job_limit, job_peak_commit_bytes=info.peak_job,
                          process_peak_commit_bytes=info.peak_process, job_messages=messages)
    finally:
        api.CloseHandle(job)
        if port:
            api.CloseHandle(port)
        if proc is not None:
            proc.wait(timeout=20)
    budget.write(stem.with_suffix('.json'), result)
    print(rep, mode, len(result.get('requests', [])), result.get('job_peak_commit_bytes'), result.get('error', ''), flush=True)


def analyze(out):
    protocol = json.loads((out / 'protocol.json').read_bytes())
    rows, reference = [], None
    for rep, order in enumerate(protocol['orders']):
        for mode in order:
            path = out / f'{rep}-{mode}.json'
            raw = json.loads(path.read_bytes())
            requests = raw.get('requests', [])
            complete = [x for x in requests if x.get('usage', {}).get('completion_tokens') == x['expected_tokens']]
            identities = [(x.get('text'), x.get('usage')) for x in requests]
            if reference is None and len(complete) == len(TRACE):
                reference = identities
            intended_shared = mode == 'shared'
            final = raw.get('final_health', {})
            counters = final.get('counters', {})
            enough_requests = len(requests) == len(TRACE) and all(x['index'] == i and
                              0 <= x['issued_s'] - TRACE[i][0] < .25 for i, x in enumerate(requests))
            audited = (enough_requests and len(complete) == len(TRACE) and identities == reference
                       and (final.get('shared_batch') is not None) == intended_shared
                       and counters.get('tokens_generated_total') == 8 + sum(count for _, count in TRACE)
                       and all(counters.get(k) == 0 for k in ('requests_failed', 'requests_rejected', 'requests_cancelled'))
                       and raw['job_limit_bytes'] == CAP and 0 < raw['job_peak_commit_bytes'] <= CAP
                       and not any(m['code'] == 10 for m in raw['job_messages']))
            latency = [x['latency_s'] for x in complete]
            finish = max((x['complete_s'] for x in complete), default=None)
            groups = {}
            for x in complete:
                m = x['metrics']
                if intended_shared:
                    groups.setdefault(m['shared_batch_id'], []).append(x)
                else:
                    groups[x['index']] = [x]
            if intended_shared:
                audited = audited and all(
                    len(g) == g[0]['metrics']['shared_batch_size'] and
                    len({(x['expected_tokens'], x['metrics']['shared_batch_provider_bytes']) for x in g}) == 1
                    for g in groups.values())
            bytes_key = 'shared_batch_provider_bytes' if intended_shared else 'streamed_bytes'
            rows.append({'replicate': rep, 'mode': mode, 'audited': audited, 'completed': len(complete),
                         'job_peak_commit_gib': raw['job_peak_commit_bytes'] / budget.GIB,
                         'trace_s': finish, 'p50_latency_s': http.percentile(latency, .5) if latency else None,
                         'p95_latency_s': http.percentile(latency, .95) if latency else None,
                         'logical_provider_bytes': sum(g[0]['metrics'][bytes_key] for g in groups.values()),
                         'batch_sizes_seen_by_requests': [x['metrics'].get('shared_batch_size') for x in complete],
                         'file_sha256': budget.sha(path)})
    budget.write(out / 'analysis.json', {'all_audited': all(r['audited'] for r in rows), 'rows': rows})
    print(json.dumps(rows, indent=2), flush=True)


def main():
    if sys.argv[1:2] == ['child']:
        if sys.stdin.readline() != 'go\n':
            raise RuntimeError('server launched without memory controller')
        sys.path.insert(0, str(ROOT))
        sys.argv = [sys.argv[0], *sys.argv[2:]]
        from app.serve import main as serve
        serve()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run', 'analyze'))
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--repeats', type=int, choices=(1, 2, 3), default=3)
    opts = parser.parse_args()
    if opts.action == 'prepare':
        prepare(opts.out, opts.repeats)
    elif opts.action == 'analyze':
        analyze(opts.out)
    else:
        protocol = json.loads((opts.out / 'protocol.json').read_bytes())
        for name, digest in protocol['identity'].items():
            if budget.sha(ROOT / name) != digest:
                raise RuntimeError(f'changed input {name}')
        for rep, modes in enumerate(protocol['orders']):
            for mode in modes:
                if not (opts.out / f'{rep}-{mode}.json').exists():
                    run_cell(opts.out, rep, mode)


if __name__ == '__main__':
    main()
