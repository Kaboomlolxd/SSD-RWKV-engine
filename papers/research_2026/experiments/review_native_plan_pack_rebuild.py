"""Audit the saved 2.9B grouped-U8 rebuild and native output without weights."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import audit_deployment_metadata as deployment

EVIDENCE = Path(__file__).resolve().parents[1] / 'evidence'
STUDY = EVIDENCE / '2026-11-25-native-plan-pack-rebuild'
REFERENCE = EVIDENCE / '2026-11-25-native-plan'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def audit(folder, reference):
    p = read(folder / 'protocol.json')
    r = read(folder / 'result.json')
    metadata = reference / 'pack_metadata'
    bound = deployment.audit(reference, metadata)
    require(p['input_metadata'] == bound, 'rebuild used different validated pack metadata')
    require(r['completed'] and r['exact_reference_parity'], 'incomplete rebuild or probe')
    require(p['checkpoint_sha256'] == r['actual_checkpoint_sha256'], 'wrong checkpoint')
    for name in ('native.log', 'packer.log'):
        require(sha(folder / name) == r[name + '_sha256'], f'changed raw log: {name}')
    for name in ('parity.json', deployment.PLAN):
        identities = [v for k, v in p['identity'].items() if k.replace('\\', '/').endswith('/' + name)]
        require(identities == [sha(reference / name)], f'changed frozen reference: {name}')
    man = folder / 'rebuilt_manifest.json'
    require(sha(man) == r['rebuilt_manifest_sha256'], 'wrong rebuilt manifest bytes')
    cooked, old = read(man), read(metadata / 'manifest.json')
    require(cooked['tensors'] == old['tensors'] and len(cooked['tensors']) == old['meta']['tensor_count'],
            'tensor entries differ')
    require((cooked['meta']['weights_sha256'], cooked['meta']['total_bytes'])
            == (bound['expected_weights_sha256'], bound['expected_weights_bytes']), 'wrong payload identity')
    require(cooked['meta']['checkpoint_sha256'] == read(folder / 'rebuilt_meta.json')['checkpoint_sha256']
            == p['checkpoint_sha256'], 'rebuild source identity differs')
    require(r['rebuild_audit'] == {**bound, 'weights_present_or_validated': True, 'rebuilt_tensor_entries_match': True},
            'rebuild byte audit did not match original pack')
    lines = [line[6:] for line in (folder / 'native.log').read_bytes().splitlines() if line.startswith(b'PROBE ')]
    require(len(lines) == 1 and json.loads(lines[0]) == r['native'], 'native output record differs from log')
    baseline = next(row for row in read(reference / 'parity.json')['conditions']
                    if row['condition'] == 'full_checkpoint')
    require(r['native']['condition'] == 'rebuilt_pack_and_plan'
            and r['native']['plan_or_checkpoint_bytes'] == bound['plan_bytes']
            and r['native']['native_layer_streaming'], 'native replay did not select the plan')
    fields = ('token_ids', 'logits_sha256', 'state_shape', 'state_sha256')
    require(all(r['native'][x] == baseline[x] for x in fields), 'output differs from checkpoint reference')
    return {'raw_result_sha256': sha(folder / 'result.json'), 'tensor_entries': len(cooked['tensors']),
            'recorded_weight_payload_sha256': bound['expected_weights_sha256'],
            'recorded_weight_payload_bytes': bound['expected_weights_bytes'],
            'token_ids': r['native']['token_ids'], 'exact_full_checkpoint_output': True,
            'raw_model_payload_included_in_audit': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=STUDY)
    parser.add_argument('--reference', type=Path, default=REFERENCE)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = json.dumps(audit(args.folder, args.reference), indent=2) + '\n'
    if args.output:
        with args.output.open('x', encoding='utf-8') as stream:
            stream.write(result)
    print(result, end='')
