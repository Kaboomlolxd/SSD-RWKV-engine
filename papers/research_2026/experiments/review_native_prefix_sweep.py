"""Compare one-sweep prefix capture with the original two-pass candidate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from review_native_prefix_replay import audit, require


def compare(two_pass, one_sweep):
    pairs = {}
    for model in ('small', 'large'):
        old, new = (root / model for root in (two_pass, one_sweep))
        protocols = [json.loads((folder / 'protocol.json').read_bytes()) for folder in (old, new)]
        fields = ('model', 'checkpoint_plan', 'pack', 'weights_sha256', 'library', 'prompts', 'schedule', 'settings')
        require(all(protocols[0][k] == protocols[1][k] for k in fields), f'changed workload or model: {model}')
        records = [audit(folder) for folder in (old, new)]
        require(all(r['all_outputs_exact'] for r in records), f'within-arm parity failed: {model}')
        result_rows = [[json.loads(line) for line in (folder / 'raw.jsonl').read_bytes().splitlines()]
                       for folder in (old, new)]
        identities = ('arm', 'label', 'prompt_ids', 'tokens', 'safe_prefix_tokens',
                      'cache_hit', 'logits_sha256', 'state_sha256')
        require(all(all(a[k] == b[k] for k in identities)
                    for a, b in zip(*result_rows, strict=True)), f'cross-candidate output differs: {model}')
        contrasts = []
        for a, b in zip(*(r['contrasts'] for r in records), strict=True):
            if a['arm'] != 'cold':
                continue
            old_extra = a['replay_provider_bytes'] - a['plain_provider_bytes']
            new_extra = b['replay_provider_bytes'] - b['plain_provider_bytes']
            require(old_extra > 0 and new_extra == 0, f'cold provider work did not match plain: {model}/{a["label"]}')
            contrasts.append({'label': a['label'], 'two_pass_extra_provider_bytes': old_extra,
                              'single_sweep_extra_provider_bytes': new_extra, 'plain_provider_bytes': b['plain_provider_bytes'],
                              'single_sweep_plain_first_token_s': b['plain_first_token_s'],
                              'single_sweep_cold_first_token_s': b['replay_first_token_s']})
        pairs[model] = {'cross_candidate_exact': True, 'cold_contrasts': contrasts,
                        'raw_sha256_by_candidate': {key: record['raw_sha256']
                                                    for key, record in zip(('two_pass', 'one_sweep'), records, strict=True)}}
    return {'comparisons': pairs, 'scope': 'Descriptive fixed-order Windows native trace. '
            'Checks exact output and logical provider work; does not measure physical I/O or estimate latency effects.'}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--two-pass', type=Path, required=True)
    cli.add_argument('--one-sweep', type=Path, required=True)
    cli.add_argument('--output', type=Path)
    args = cli.parse_args()
    rendered = json.dumps(compare(args.two_pass, args.one_sweep), indent=2, allow_nan=False) + '\n'
    if args.output:
        with args.output.open('x', encoding='utf8') as file:
            file.write(rendered)
    print(rendered, end='')
