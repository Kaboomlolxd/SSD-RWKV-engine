"""Audit native storage measurements without Windows or model assets."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics

from review_http_shared_trace import require

EVIDENCE = Path(__file__).resolve().parents[1] / 'evidence/2026-11-25-generation-io-v2'
READ_BYTES = 'Disk Read Bytes/sec'
READ_OPS = 'Disk Reads/sec'


def check_delta(before, after, reported):
    expected = {key: after[key] - before[key] for key in before}
    require(reported == expected and all(v >= 0 for v in expected.values()), 'invalid counter delta')
    return expected


def audit(folder):
    protocol = json.loads((folder / 'protocol.json').read_bytes())
    order = protocol['order']
    require(order == [['buffered', 'direct'], ['direct', 'buffered'], ['buffered', 'direct']], 'unexpected trial order')
    rows, pairs = [], []
    reference = None
    for rep, trial in enumerate(order):
        by_mode = {}
        for mode in trial:
            path = folder / f'{rep}-{mode}.json'
            raw = path.read_bytes()
            cell = json.loads(raw)
            require(cell['replicate'] == rep and cell['mode'] == mode
                    and cell['returncode'] == 0 and not cell['timed_out'], f'{path.stem}: unsuccessful run')
            log = path.with_suffix('.log').read_bytes()
            require(hashlib.sha256(log).hexdigest() == cell['log_sha256'], f'{path.stem}: log changed')
            events = cell['events']
            require(events == [json.loads(line[8:]) for line in log.splitlines() if line.startswith(b'STORAGE ')],
                    f'{path.stem}: events disagree with log')
            require([e['event'] for e in events] == ['loading', 'loaded', 'warming_pack', 'warmup_complete',
                    'idle', 'generation_complete'], f'{path.stem}: missing stages')
            loading, loaded, _, warm, idle, done = events
            require(loading['mode'] == mode and warm['pack_bytes'] == loaded['weight_file_bytes']
                    and len(warm['tokens']) == 1 and idle['seconds'] >= 3, f'{path.stem}: wrong warmup or mode')
            counts = check_delta(done['reader_before'], done['reader_after'], done['reader_delta'])
            disk = check_delta(done['disk_before'], done['disk_after'], done['disk_delta'])
            idle_disk = check_delta(idle['before'], idle['after'], idle['delta'])
            require(counts['requested_bytes'] % loaded['alignment'] == 0
                    and counts['requested_bytes'] >= counts['returned_bytes'] >= counts['delivered_bytes'] > 0
                    and counts['calls'] > 0 and done['logical_provider_bytes'] > 0, f'{path.stem}: invalid reader metrics')
            times = done['token_times']
            require(len(times) == len(done['tokens']) == protocol['tokens']
                    and 0 < times[0] <= times[-1] <= done['seconds'] and times == sorted(times),
                    f'{path.stem}: malformed generation')
            identity = (loaded['alignment'], warm['tokens'], done['tokens'], counts, done['logical_provider_bytes'])
            if reference is None:
                reference = identity
            require(identity == reference, f'{path.stem}: output tokens or amount of reader work changed')
            row = dict(replicate=rep, mode=mode, seconds=done['seconds'], first_token_s=times[0],
                       idle_seconds=idle['seconds'], idle_disk_bytes=idle_disk[READ_BYTES],
                       disk_bytes=disk[READ_BYTES], disk_ops=disk[READ_OPS], reads=counts,
                       logical_provider_bytes=done['logical_provider_bytes'],
                       disk_to_reader_ratio=disk[READ_BYTES] / counts['returned_bytes'],
                       sha256=hashlib.sha256(raw).hexdigest(), log_sha256=cell['log_sha256'])
            rows.append(row)
            by_mode[mode] = row
        a, b = by_mode['buffered'], by_mode['direct']
        pairs.append(dict(replicate=rep, direct_over_buffered_wall=b['seconds'] / a['seconds'],
                          direct_minus_buffered_device_bytes=b['disk_bytes'] - a['disk_bytes']))
    fields = ('seconds', 'first_token_s', 'idle_disk_bytes', 'disk_bytes', 'disk_ops', 'disk_to_reader_ratio')
    summary = {mode: {key: dict(median=statistics.median(vals), min=min(vals), max=max(vals))
                      for key in fields for vals in [[r[key] for r in rows if r['mode'] == mode]]}
               for mode in order[0]}
    return dict(passed=True, token_ids=reference[2], exact_token_and_reader_work_match=True,
                per_run=rows, pairs=pairs, summary=summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=EVIDENCE)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    rendered = json.dumps(audit(args.folder), indent=2, allow_nan=False) + '\n'
    if args.output:
        with args.output.open('x', encoding='utf8') as stream:
            stream.write(rendered)
    print(rendered, end='')
