"""Recompute paired first-token results and verify exact native output parity."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median

ARMS = ('plain', 'cold', 'warm')
MODELS = {'small': 6, 'large': 3}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def stats(values):
    return {'min': min(values), 'median': median(values), 'max': max(values)}


def audit(folder):
    protocol = (folder / 'protocol.json').read_bytes()
    p = json.loads(protocol)
    blocks = p['rounds']
    count = MODELS[p['model']]
    require(count == len(blocks) and len({tuple(b['order']) for b in blocks}) == count
            and all(set(b['order']) == set(ARMS) for b in blocks), 'incomplete arm rotation')
    require(all(Counter(b['order'][i] for b in blocks) == Counter({a: count // 3 for a in ARMS})
                for i in range(3)), 'arm assignment is not position balanced')
    per_round, references = [], {}
    for i, block in enumerate(blocks):
        require(block['round'] == i and set(p['prompts']) == {block['prime'], block['target']},
                'wrong round or prime request')
        log = (folder / f'round-{i}.log').read_bytes()
        raw = (folder / f'round-{i}.json').read_bytes()
        r = json.loads(raw)
        events = [json.loads(line[6:]) for line in log.splitlines() if line.startswith(b'TRIAL ')]
        require((r['round'], r['returncode'], r['log_sha256'], r['events']) == (i, 0, sha(log), events),
                f'round {i} record does not match the raw log')
        require([e['phase'] for e in events] == ['load', 'warmup', 'prime', *block['order']],
                f'round {i} missing or reordered events')
        load, warmup, prime, *observations = events
        require(load['seconds'] > 0 and not warmup['cache_hit'] and not prime['cache_hit']
                and prime['label'] == block['prime'] and prime['cache_state_bytes'] > 0, f'round {i} setup failed')
        by_arm = {e['phase']: e for e in observations}
        ref = by_arm['plain']
        fields = ('prompt_ids', 'tokens', 'last_logits_sha256', 'last_state_sha256', 'safe_prefix_tokens')
        for a, e in by_arm.items():
            require(e['label'] == block['target'] and 0 < e['first_token_s'] <= e['request_s']
                    and 0 < e['prefill_s'] <= e['first_token_s'] and e['provider_bytes'] > 0
                    and len(e['tokens']) == p['generated_tokens']
                    and 0 < e['safe_prefix_tokens'] < len(e['prompt_ids']),
                    f'round {i} invalid {a} measurement')
            signature = [e[key] for key in fields]
            previous = references.setdefault(e['label'], signature)
            require(signature == previous, f'round {i} {a} output differs')
            require(e['cache_hit'] == (a == 'warm') and
                    e['cache_state_bytes'] == (0 if a == 'plain' else prime['cache_state_bytes']),
                    f'round {i} {a} cache state differs')
        require(prime['prompt_ids'][:prime['safe_prefix_tokens']]
                == ref['prompt_ids'][:ref['safe_prefix_tokens']], f'round {i} primed a different prefix')
        require(by_arm['cold']['provider_bytes'] == ref['provider_bytes'], f'round {i} cold adds provider traffic')
        per_round.append({
            'index': i, 'label': block['target'], 'order': block['order'], 'sha256': sha(raw), 'log_sha256': sha(log),
            'plain_tokens': len(ref['prompt_ids']), 'cached_prefix_tokens': ref['safe_prefix_tokens'],
            'snapshot_bytes': prime['cache_state_bytes'],
            'first_token_s': {a: e['first_token_s'] for a, e in by_arm.items()},
            'request_s': {a: e['request_s'] for a, e in by_arm.items()},
            'prefill_s': {a: e['prefill_s'] for a, e in by_arm.items()},
            'provider_bytes': {a: e['provider_bytes'] for a, e in by_arm.items()},
        })
    aggregate = {
        metric: {a: stats([r[metric][a] for r in per_round]) for a in ARMS}
        for metric in ('first_token_s', 'request_s', 'prefill_s', 'provider_bytes')
    }
    paired = {f'plain_over_{a}_first_token': stats([r['first_token_s']['plain'] / r['first_token_s'][a]
                                                  for r in per_round]) for a in ('cold', 'warm')}
    return {'model': p['model'], 'protocol_sha256': sha(protocol), 'rounds': count, 'exact_outputs': True,
            'cold_provider_bytes_equal_plain': True, 'absolute': aggregate, 'paired': paired,
            'per_round': per_round, 'scope': p['scope']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    summary = json.dumps(audit(args.folder), indent=2, allow_nan=False) + '\n'
    if args.output:
        with args.output.open('x', encoding='utf8') as out:
            out.write(summary)
    print(summary, end='')
