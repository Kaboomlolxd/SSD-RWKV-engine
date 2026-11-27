"""Check the same-process HTTP study from raw records with only the stdlib."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics

from review_http_shared_trace import pct, require

EVIDENCE = Path(__file__).resolve().parents[1] / 'evidence/2026-11-25-http-queue-control'


def audit(folder):
    protocol = json.loads((folder / 'protocol.json').read_bytes())
    trace = protocol['rows']
    expect_tokens = sum(row[1] for row in trace)
    modes = {'queue1': 1, 'queue4': 4}
    reference, rows, pairs = None, [], []
    require(protocol['orders'] == [['queue1', 'queue4'], ['queue4', 'queue1'], ['queue1', 'queue4']],
            'unexpected trial order')
    for rep, order in enumerate(protocol['orders']):
        by_mode = {}
        for mode in order:
            size = modes[mode]
            tag = f'{rep}-{mode}'
            payload = (folder / f'{tag}.json').read_bytes()
            cell = json.loads(payload)
            require('error' not in cell and (cell['replicate'], cell['mode']) == (rep, mode), tag)
            # The server also takes switches without values.
            def arg(key):
                return cell['server_args'][cell['server_args'].index(key) + 1]
            require(arg('--workers') == '1' and arg('--shared-batch-size') == str(size)
                    and arg('--shared-batch-wait-ms') == '0'
                    and cell['environment'] == protocol['environment'], f'{tag}: wrong configuration')
            require(cell['job_limit_bytes'] == protocol['cap_bytes']
                    and 0 < cell['job_peak_commit_bytes'] <= protocol['cap_bytes'], f'{tag}: invalid peak')
            launches = [msg['pid'] for msg in cell['job_messages'] if msg['code'] == 6]
            require(cell['server_pid'] in launches and all(msg['code'] != 10 for msg in cell['job_messages']),
                    f'{tag}: launcher outside study job or cap event')
            for health in (cell['initial_health'], cell['final_health']):
                pool = health['workers']
                require(health['ready'] and health['mode'] == 'streaming' and health['backend'] == 'chatrwkv'
                        and health['shared_batch']['max_batch_size'] == size
                        and pool['worker_count'] == pool['healthy_workers'] == 1 and not pool['degraded']
                        and pool['workers'] == [], f'{tag}: expected a local engine without worker slots')
            counters = cell['final_health']['counters']
            require(counters['requests_total'] == len(trace) + 4
                    and counters['tokens_generated_total'] == expect_tokens + 8
                    and all(counters[k] == 0 for k in ('requests_failed', 'requests_rejected',
                                                     'requests_cancelled', 'worker_failures')),
                    f'{tag}: wrong request counters')
            outputs, groups, latencies = [], {}, []
            requests = cell['requests']
            require(len(requests) == len(trace), f'{tag}: incomplete request list')
            for idx, (req, (at, limit, _)) in enumerate(zip(requests, trace, strict=True)):
                usage, metric = req['usage'], req['metrics']
                require(req['index'] == idx and req['scheduled_s'] == at and 0 <= req['issued_s'] - at < .25
                        and limit == req['expected_tokens'] == usage['completion_tokens']
                        and usage['total_tokens'] == limit + usage['prompt_tokens'] and usage['prompt_tokens'] > 0
                        and abs(req['complete_s'] - req['issued_s'] - req['latency_s']) < 1e-6
                        and req['latency_s'] > 0 and metric['queue_wait_s'] >= 0,
                        f'{tag}: invalid request {idx}')
                outputs.append([req['text'], usage])
                groups.setdefault(metric['shared_batch_id'], []).append(
                    (idx, limit, metric['shared_batch_size'], metric['shared_batch_provider_bytes']))
                latencies.append(req['latency_s'])
            if reference is None:
                reference = outputs
            require(outputs == reference, f'{tag}: text or usage mismatch')
            for group in groups.values():
                first, _, width, weight_bytes = group[0]
                require(len(group) == width <= size and weight_bytes > 0
                        and all(row[1:] == group[0][1:] for row in group)
                        and [row[0] for row in group] == list(range(first, first + len(group))),
                        f'{tag}: inconsistent group')
            row = dict(replicate=rep, mode=mode, trace_s=max(r['complete_s'] for r in requests),
                       p50_s=pct(latencies, .5), p95_s=pct(latencies, .95),
                       peak_commit_gib=cell['job_peak_commit_bytes'] / 2**30,
                       logical_bytes=sum(group[0][-1] for group in groups.values()),
                       group_sizes=[len(g) for g in groups.values()], sha256=hashlib.sha256(payload).hexdigest())
            by_mode[mode] = row
            rows.append(row)
        first, second = by_mode['queue1'], by_mode['queue4']
        pairs.append(dict(replicate=rep, ratio=first['trace_s'] / second['trace_s'],
                          byte_reduction=1 - second['logical_bytes'] / first['logical_bytes']))
    fields = ('trace_s', 'p50_s', 'p95_s', 'peak_commit_gib', 'logical_bytes')
    summary = {mode: {k: dict(median=statistics.median(v), min=min(v), max=max(v))
                      for k in fields for v in [[row[k] for row in rows if row['mode'] == mode]]}
               for mode in modes}
    return dict(passed=True, exact_decoded_text_and_usage_parity=True, per_trace=rows, pairs=pairs, summary=summary,
                median_paired_trace_ratio=statistics.median(p['ratio'] for p in pairs),
                median_paired_byte_reduction=statistics.median(p['byte_reduction'] for p in pairs),
                total_completed_requests=len(trace) * len(rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=EVIDENCE)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    rendered = json.dumps(audit(args.folder), indent=2, allow_nan=False) + '\n'
    if args.output:
        with args.output.open('x', encoding='utf-8') as stream:
            stream.write(rendered)
    print(rendered, end='')
