"""Recompute the embedding study's cap outcomes and exact output comparisons."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics

from review_http_shared_trace import require

EVIDENCE = Path(__file__).resolve().parents[1] / 'evidence/2026-11-25-native-row-embedding'
GIB = 2**30


def audit(folder):
    protocol_path = folder / 'protocol.json'
    protocol = json.loads(protocol_path.read_bytes())
    results, references, cells = [], [], set()
    for index, (cap, mode) in enumerate(protocol['cells']):
        require(mode in {'rows', 'dense'} and 0 < cap, f'unknown arm at {index}')
        stem = folder / f'{index}-{cap}-{mode}'
        raw, log = stem.with_suffix('.json').read_bytes(), stem.with_suffix('.log').read_bytes()
        rec = json.loads(raw)
        require(rec['configuration'] == mode and rec['limit_bytes'] == cap, f'wrong arm at {index}')
        events = rec['events']
        require(events == [json.loads(s[7:]) for s in log.splitlines() if s.startswith(b'BUDGET ')],
                f'event/log mismatch at {index}')
        seen_limit = any(msg['code'] == 10 for msg in rec['job_messages'])
        require(any(msg['code'] == 6 for msg in rec['job_messages']), f'no job process at {index}')
        success = rec['returncode'] == 0 and events and events[-1]['event'] == 'trace_done'
        require(bool(success) == rec['complete'], f'bad outcome at {index}')
        requests = [ev for ev in events if ev['event'] == 'request_done']
        before = next((e for e in events if e['event'] == 'before_globals'), None)
        after = next((e for e in events if e['event'] == 'after_globals'), None)
        if after:
            require(before is not None and after['row_embedding_active'] == (mode == 'rows'),
                    f'unexpected implementation at {index}')
        if success:
            require(after is not None and not seen_limit and 0 < rec['job_peak_commit_bytes'] <= cap,
                    f'ambiguous successful outcome at {index}')
            require(len(requests) == len(protocol['rows']) and all(
                    r['index'] == i and r['packed_head_active'] and r['provider_bytes'] > 0
                    and len(r['token_ids']) == protocol['max_tokens']
                    and len(r['logits_sha256']) == len(r['state_sha256']) == 64
                    for i, r in enumerate(requests)), f'incomplete trace at {index}')
            references.append((mode, [[r[k] for k in ('token_ids', 'logits_sha256', 'state_sha256')] for r in requests]))
        cells.add((cap, mode))
        results.append(dict(index=index, cap_gib=cap / GIB, mode=mode, complete=bool(success),
                       cap_event=seen_limit, returncode=rec['returncode'],
                       started_globals=before is not None, completed_globals=after is not None,
                       embedding_cast_in_fault_stack=b'pack_codec.py", line 143 in decode_scale_u8_grouped_to_tensor' in log,
                       job_peak_gib=rec['job_peak_commit_bytes'] / GIB,
                       process_peak_working_set_gib=max((e['memory']['peak_rss'] / GIB for e in events if 'memory' in e),
                                                        default=None),
                       trace_seconds=events[-1]['seconds'] if success else None,
                       first_token_s=[r['first_token_s'] for r in requests],
                       provider_bytes=[r['provider_bytes'] for r in requests],
                       record_sha256=hashlib.sha256(raw).hexdigest(), log_sha256=hashlib.sha256(log).hexdigest()))
    summary = []
    for cap, mode in sorted(cells):
        group = [r for r in results if r['cap_gib'] == cap / GIB and r['mode'] == mode]
        done = [r for r in group if r['complete']]
        medians = {k: statistics.median(r[k] for r in done) for k in
                   ('job_peak_gib', 'process_peak_working_set_gib', 'trace_seconds')} if done else {}
        summary.append(dict(cap_gib=cap / GIB, mode=mode, attempts=len(group),
                            complete=len(done), successful_medians=medians))
    output_identity = bool(references) and all(out == references[0][1] for _, out in references)
    return dict(protocol_sha256=hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
                per_run=results, summary=summary, all_successful_outputs_exact=output_identity,
                matched_modes=sorted({mode for mode, _ in references}) if output_identity else [],
                reference_outputs=references[0][1] if output_identity else None)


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
