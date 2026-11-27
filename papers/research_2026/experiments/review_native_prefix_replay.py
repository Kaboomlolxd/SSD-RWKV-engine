"""Audit cache eligibility, exact numerical parity and timing of a native replay."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(folder):
    protocol = json.loads((folder / 'protocol.json').read_bytes())
    raw = (folder / 'raw.jsonl').read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    require([[row['arm'], row['label']] for row in rows] == protocol['schedule'], 'incomplete or altered schedule')
    plain = {row['label']: row for row in rows if row['arm'] == 'plain'}
    contrasts = []
    expected_equal = ('prompt_ids', 'tokens', 'safe_prefix_tokens', 'logits_sha256', 'state_sha256')
    for row in rows:
        arm, label = row['arm'], row['label']
        require(0 < row['first_token_seconds'] <= row['seconds'] and row['provider_bytes'] > 0
                and 0 < row['prefill_seconds'] <= row['seconds'] and len(row['tokens']) == 3,
                f'unexpected measurement: {arm}/{label}')
        safe = row['safe_prefix_tokens']
        require(0 <= safe < len(row['prompt_ids']), f'bad prefix length: {arm}/{label}')
        require(row['cache_hit'] == (arm == 'warm' and safe > 0), f'unexpected cache outcome: {arm}/{label}')
        if arm in ('plain', 'warmup'):
            continue
        reference = plain[label]
        equal = {field: row[field] == reference[field] for field in expected_equal}
        contrasts.append({
            'arm': arm, 'label': label, 'hit': row['cache_hit'], 'safe_prefix_tokens': safe,
            'full_prompt_tokens': len(row['prompt_ids']), 'comparisons': equal,
            'plain_prefill_s': reference['prefill_seconds'], 'replay_prefill_s': row['prefill_seconds'],
            'plain_first_token_s': reference['first_token_seconds'], 'replay_first_token_s': row['first_token_seconds'],
            'plain_provider_bytes': reference['provider_bytes'], 'replay_provider_bytes': row['provider_bytes'],
        })
    return {
        'model': protocol['model'], 'raw_sha256': hashlib.sha256(raw).hexdigest(),
        'all_outputs_exact': all(all(row['comparisons'].values()) for row in contrasts), 'contrasts': contrasts,
        'scope': 'Fixed-order, warmed process. Exact comparisons use final logits and recurrent state. '
                 'Times describe this trace and do not estimate general cache speedup.',
    }


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--folder', type=Path, required=True)
    cli.add_argument('--output', type=Path)
    args = cli.parse_args()
    out = json.dumps(audit(args.folder), indent=2, allow_nan=False) + '\n'
    if args.output is not None:
        with args.output.open('x', encoding='utf-8') as stream:
            stream.write(out)
    print(out, end='')
