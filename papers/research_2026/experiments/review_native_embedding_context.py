"""Audit prefill context and embedding traffic from saved native records."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics

from review_http_shared_trace import require

EVIDENCE = Path(__file__).resolve().parents[1] / 'evidence/2026-11-25-native-embedding-context'
GIB = 2**30
# The 2.9B embedding has width 2560 and 80 groups of 32 values.
ROW_BYTES = 2560 + 80 * 8


def summarize(values):
    if values:
        return dict(median=statistics.median(values), min=min(values), max=max(values))
    return None


def audit(folder):
    protocol_raw = (folder / 'protocol.json').read_bytes()
    protocol = json.loads(protocol_raw)
    inputs, generation = protocol['inputs'], protocol['generated_tokens']
    labels = set(inputs) - {'warm'}
    forward = ['32-repeat', '32-distinct', '256-distinct', '256-repeat']
    backward = forward[::-1]
    expected_cells = [[5 * GIB, 'dense', forward], [5 * GIB, 'rows', forward],
                      [3 * GIB, 'rows', forward], [3 * GIB, 'rows', backward],
                      [5 * GIB, 'rows', backward], [5 * GIB, 'dense', backward]]
    require(protocol['cells'] == expected_cells and labels == set(forward) and generation == 2,
            'protocol does not match the six-cell comparison')
    require((len(inputs['warm']), len(set(inputs['warm']))) == (8, 8), 'wrong warmup sequence')
    for label in labels:
        length, diversity = label.split('-')
        require(len(inputs[label]) == int(length)
                and len(set(inputs[label])) == (4 if diversity == 'repeat' else int(length)),
                f'prompt length or diversity differs: {label}')
    references, measurements, runs = {}, {}, []
    for idx, (cap, arm, order) in enumerate(protocol['cells']):
        stem = folder / f'{idx}-{cap}-{arm}'
        raw, log = stem.with_suffix('.json').read_bytes(), stem.with_suffix('.log').read_bytes()
        job = json.loads(raw)
        require((job['index'], job['cap_bytes'], job['mode']) == (idx, cap, arm), f'wrong trial: {stem}')
        require(job['log_sha256'] == hashlib.sha256(log).hexdigest(), f'changed log: {stem}')
        events = job['events']
        require(events == [json.loads(line[8:]) for line in log.splitlines() if line.startswith(b'CONTEXT ')],
                f'different log and JSON event streams: {stem}')
        require(any(msg['code'] == 6 for msg in job['job_messages']), f'no Job launch record: {stem}')
        cap_event = any(msg['code'] == 10 for msg in job['job_messages'])
        done = [ev for ev in events if ev['event'] == 'request_done']
        completed = bool(events) and events[-1]['event'] == 'complete' and job['returncode'] == 0
        attempts = ['warm', *order]
        starts = [ev['label'] for ev in events if ev['event'] == 'request_start']
        require([r['label'] for r in done] == attempts[: len(done)], f'wrong request sequence: {stem}')
        require(starts == attempts[:len(starts)] and len(done) <= len(starts) <= len(done) + 1,
                f'wrong started request sequence: {stem}')
        if completed:
            require(not cap_event and not job['timed_out'] and 0 < job['job_peak_bytes'] <= cap
                    and len(done) == len(attempts), f'ambiguous success: {stem}')
        record = {}
        for ev in done:
            label, stages = ev['label'], ev['lookup']
            ids = inputs[label]
            n, u = len(ids), len(set(ids))
            require((stages[0]['length'], stages[0]['distinct']) == (n, u)
                    and all((s['length'], s['distinct']) == (1, 1) for s in stages[1:])
                    and len(stages) == generation + 1 and len(ev['tokens']) == len(ev['token_times']) == generation
                    and 0 < stages[0]['seconds'] <= ev['prefill_s'] <= ev['seconds']
                    and all(stage['seconds'] > 0 for stage in stages)
                    and 0 < ev['token_times'][0] <= ev['token_times'][-1] <= ev['seconds']
                    and ev['logical_bytes'] > 0, f'wrong measurements: {stem}/{label}')
            signature = [ev['tokens'], ev['logits_sha256'], ev['state_sha256'],
                         [s['bytes_sha256'] for s in stages]]
            if label not in references:
                references[label] = signature
            require(references[label] == signature, f'output or embedding differs: {stem}/{label}')
            record[label] = dict(prompt_tokens=n, distinct=u, prompt_embedding_ms=1000 * stages[0]['seconds'],
                                 prefill_s=ev['prefill_s'], completion_s=ev['seconds'],
                                 first_token_s=ev['token_times'][0], logical_bytes=ev['logical_bytes'])
        runs.append(dict(index=idx, cap_gib=cap / GIB, arm=arm, complete=completed, cap_event=cap_event,
                         job_peak_gib=job['job_peak_bytes'] / GIB if job['job_peak_bytes'] is not None else None,
                         working_set_gib=max((e['memory']['peak_rss'] / GIB for e in events if 'memory' in e), default=None),
                         per_prompt=record, returncode=job['returncode'],
                         sha256=hashlib.sha256(raw).hexdigest(), log_sha256=job['log_sha256']))
        measurements.setdefault((cap / GIB, arm), []).append(runs[-1])
    cells, contrasts = [], []
    for (cap, arm), records in sorted(measurements.items()):
        completed = [r for r in records if r['complete']]
        cells.append(dict(cap_gib=cap, arm=arm, attempted=len(records), completed=len(completed),
                          job_peak_gib=summarize([r['job_peak_gib'] for r in completed]),
                          working_set_gib=summarize([r['working_set_gib'] for r in completed])))
    dense, rows = (measurements[(5., arm)] for arm in ('dense', 'rows'))
    for label in sorted(labels):
        pairs = []
        for d, r in zip(dense, rows, strict=True):
            if d['complete'] and r['complete']:
                require(protocol['cells'][d['index']][2] == protocol['cells'][r['index']][2], 'pair order differs')
                dp, rp = d['per_prompt'][label], r['per_prompt'][label]
                expected = (len(set(inputs[label])) + generation) * ROW_BYTES
                require(rp['logical_bytes'] - dp['logical_bytes'] == expected, f'row byte accounting differs: {label}')
                pairs.append(dict(dense_lookup_ms=dp['prompt_embedding_ms'], rows_lookup_ms=rp['prompt_embedding_ms'],
                                  dense_prefill_s=dp['prefill_s'], rows_prefill_s=rp['prefill_s'],
                                  dense_request_s=dp['completion_s'], rows_request_s=rp['completion_s'],
                                  extra_logical_bytes=expected, shared_logical_bytes=dp['logical_bytes']))
        contrasts.append(dict(label=label, paired_runs=pairs))
    completed_long = [p for r in runs if r['complete'] for name, p in r['per_prompt'].items()
                      if name.startswith('256-')]
    return dict(protocol_sha256=hashlib.sha256(protocol_raw).hexdigest(),
                all_completed_responses_exact=bool(references), response_hashes=references,
                summary=cells, matched_5gib=contrasts, per_run=runs,
                completed_context_outcomes=sum(len(r['per_prompt'].keys() - {'warm'}) for r in runs if r['complete']),
                peak_commit_reduction_5gib_pct=(
                    100 * (1 - statistics.median(r['job_peak_gib'] for r in rows)
                           / statistics.median(d['job_peak_gib'] for d in dense))
                    if all(r['complete'] for r in (*dense, *rows)) else None),
                prefill_256_s=summarize([p['prefill_s'] for p in completed_long]),
                prompt_lookup_256_ms=summarize([p['prompt_embedding_ms'] for p in completed_long]),
                prompt_lookup_256_share_pct=summarize(
                    [0.1 * p['prompt_embedding_ms'] / p['prefill_s'] for p in completed_long]))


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
