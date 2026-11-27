"""Recheck the operating-system portability replay from recorded native outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(folder, reference):
    windows_path = reference / 'results.json'
    protocol_path = reference / 'protocol.json'
    source_path = folder / 'runtime-source-identity.json'
    raw_path = folder / 'raw.jsonl'
    p = json.loads((folder / 'execution-protocol.json').read_bytes())
    original = json.loads(protocol_path.read_bytes())
    windows = json.loads(windows_path.read_bytes())['rows']
    raw = raw_path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    for key, path in (('reference_protocol_sha256', protocol_path),
                      ('windows_results_sha256', windows_path),
                      ('source_identity_sha256', source_path)):
        require(hashlib.sha256(path.read_bytes()).hexdigest() == p[key], f'artifact differs: {path}')
    require((folder / 'exit-status.txt').read_text().strip() == '0', 'native replay exited with an error')
    require(p['platform'].startswith('Linux-'), 'expected native Linux execution')
    require(p['prompts'] == original['prompts'] and p['tokens_per_prompt'] == original['tokens_per_prompt'],
            'recorded protocol changed the prompt or token budget')
    require(all(p['model_identities'][Path(name).name] == digest
                for name, digest in original['identity'].items()
                if Path(name).suffix in {'.bin', '.plan'} or name.endswith(('manifest.json', 'meta.json'))),
            'recorded model input differs from the Windows protocol')
    fields = ('token_ids', 'state_shape', 'logits_sha256', 'state_sha256')
    require([r['prompt'] for r in rows] == p['prompts'], 'incomplete or altered replay')
    comparisons = []
    for index, (r, w) in enumerate(zip(rows, windows, strict=True)):
        planned, full = (r['records'][name] for name in ('plan', 'checkpoint'))
        require(r['order'] == (['checkpoint', 'plan'] if index % 2 else ['plan', 'checkpoint']),
                f'changed comparison order in {index}')
        require(all(x['path_active'] and len(x['token_ids']) == p['tokens_per_prompt'] for x in (planned, full)),
                f'wrong engine path or output length in {index}')
        same_machine_os = {field: planned[field] == full[field] for field in fields}
        windows_plan = next(row for row in w['records'] if row['condition'] == 'metadata_plan')
        cross = {field: planned[field] == windows_plan[field] for field in fields}
        require(all(same_machine_os.values()) and r['exact_linux_parity'] == same_machine_os and r['valid'],
                f'within-Linux mismatch in {index}')
        require(r['windows_to_linux_parity'] == cross, f'cross-platform audit mismatch in {index}')
        comparisons.append(cross)
    return {
        'raw_sha256': hashlib.sha256(raw).hexdigest(), 'exact_plan_vs_checkpoint_on_linux': True,
        'windows_vs_linux_prompts_matching': {
            key: sum(r[key] for r in comparisons) for key in fields},
        'prompts': len(rows), 'scope': p['scope'],
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', required=True, type=Path)
    parser.add_argument('--reference', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'evidence/2026-11-25-native-plan-small')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    text = json.dumps(audit(args.folder, args.reference), indent=2) + '\n'
    if args.output:
        with args.output.open('x', encoding='utf-8') as out:
            out.write(text)
    print(text, end='')
