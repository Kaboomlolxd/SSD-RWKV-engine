"""Independently audit saved shared HTTP traces without Windows or model inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / 'papers/research_2026/evidence/2026-11-25-http-shared-trace-v2'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pct(samples, q):
    values = sorted(samples)
    index = (len(values) - 1) * q
    lower = int(index)
    return values[lower] + (index - lower) * (values[min(len(values) - 1, lower + 1)] - values[lower])


def audit(folder):
    protocol = json.loads((folder / 'protocol.json').read_bytes())
    trace = protocol['rows']
    expected_tokens = sum(row[1] for row in trace)
    cap = protocol['cap_bytes']
    measured = []
    reference = None
    for replicate, order in enumerate(protocol['orders']):
        for mode in order:
            path = folder / f'{replicate}-{mode}.json'
            raw = json.loads(path.read_bytes())
            tag = path.stem
            require(raw['mode'] == mode and raw['replicate'] == replicate, f'{tag}: incorrect cell')
            emitted = raw['job_messages']
            launched = {entry['pid'] for entry in emitted if entry['code'] == 6}
            require(raw['job_limit_bytes'] == cap and 0 < raw['job_peak_commit_bytes'] <= cap
                    and not any(entry['code'] == 10 for entry in emitted), f'{tag}: ambiguous cap outcome')
            initial, final = raw['initial_health'], raw['final_health']
            n_workers = 4 if mode == 'workers4' else 1
            for health in (initial, final):
                pool = health['workers']
                require(health['ready'] and health['backend'] == 'chatrwkv' and health['mode'] == 'streaming'
                        and pool['worker_count'] == n_workers and pool['healthy_workers'] == n_workers
                        and not pool['degraded'] and (health['shared_batch'] is not None) == (mode == 'shared'),
                        f'{tag}: unexpected serving path')
                require(all(slot['pid'] in launched for slot in pool['workers']), f'{tag}: worker outside controller job')
            counts = final['counters']
            require(counts['requests_total'] == len(trace) + 4 and counts['tokens_generated_total'] == expected_tokens + 8
                    and all(counts[key] == 0 for key in ('requests_failed', 'requests_rejected', 'requests_cancelled', 'worker_failures')),
                    f'{tag}: invalid counters')
            rows = raw['requests']
            require(len(rows) == len(trace), f'{tag}: wrong response count')
            outputs, batches = [], {}
            for index, (actual, expected) in enumerate(zip(rows, trace, strict=True)):
                offset, tokens, _prompt = expected
                use = actual['usage']
                require(actual['index'] == index and 0 <= actual['issued_s'] - offset < .25
                        and actual['expected_tokens'] == tokens == use['completion_tokens']
                        and use['total_tokens'] == tokens + use['prompt_tokens']
                        and use['prompt_tokens'] > 0 and abs(actual['complete_s'] - actual['issued_s'] - actual['latency_s']) < 1e-6,
                        f'{tag}: wrong request accounting at {index}')
                outputs.append([actual['text'], use])
                metric = actual['metrics']
                batch = metric['shared_batch_id'] if mode == 'shared' else index
                logical_bytes = metric['shared_batch_provider_bytes' if mode == 'shared' else 'streamed_bytes']
                require(logical_bytes > 0, f'{tag}: missing logical bytes')
                batches.setdefault(batch, []).append([index, tokens, logical_bytes, metric.get('shared_batch_size', 1)])
            if reference is None:
                reference = outputs
            require(outputs == reference, f'{tag}: decoded output or usage differs')
            for group in batches.values():
                require(len(group) == group[0][3] and all(row[1:] == group[0][1:] for row in group)
                        and (mode != 'shared' or len(group) <= final['shared_batch']['max_batch_size']), f'{tag}: inconsistent batch group')
            measures = [row['latency_s'] for row in rows]
            measured.append({'replicate': replicate, 'mode': mode, 'trace_s': max(row['complete_s'] for row in rows),
                             'p50_s': pct(measures, .5), 'p95_s': pct(measures, .95),
                             'peak_commit_gib': raw['job_peak_commit_bytes'] / (1024 ** 3),
                             'logical_bytes': sum(group[0][2] for group in batches.values()),
                             'group_sizes': [len(g) for g in batches.values()],
                             'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    stats = {}
    for mode in protocol['orders'][0]:
        cells = [row for row in measured if row['mode'] == mode]
        stats[mode] = {k: {'median': statistics.median(v), 'min': min(v), 'max': max(v)}
                       for k in ('trace_s', 'p50_s', 'p95_s', 'peak_commit_gib', 'logical_bytes')
                       for v in [[row[k] for row in cells]]}
    return {'passed': True, 'exact_decoded_text_and_usage_parity': True,
            'total_completed_requests': len(measured) * len(trace), 'per_trace': measured, 'summary': stats}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=EVIDENCE)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    record = audit(args.folder)
    if args.output:
        with args.output.open('x', encoding='utf8') as out:
            json.dump(record, out, indent=2, allow_nan=False)
            out.write('\n')
    print(json.dumps(record['summary'], indent=2))
