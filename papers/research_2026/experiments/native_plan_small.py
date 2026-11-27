"""Check metadata-plan parity on a second model and pack representation."""
import json
import os
import sys

import native_plan_parity as pair


ROOT = pair.ROOT
OUT = ROOT / 'papers/research_2026/evidence/2026-11-25-native-plan-small'
FULL = ROOT / 'test_model/rwkv7-g1d-0.1b-20260129-ctx8192-FP16.bin'
PACK = ROOT / 'test_model/runtime_pack'
DLL = ROOT / 'tmp/native-commit-build/bin/librwkv.dll'
PROMPTS = (
    'Name two differences between temperature and pressure.',
    'The laboratory recorded an unusual reading at dawn. To check it, the team',
    'Describe a practical way to make a scientific result easier to reproduce.',
)


def write(name, record):
    with (OUT / name).open('x', encoding='utf8') as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'protocol.json').exists():
        raise FileExistsError(OUT / 'protocol.json')
    pair.controlled_environment()
    os.environ.update(RWKVCPP_NATIVE_U8='0', RWKVCPP_NATIVE_U8_PACKED_ONLY='0', RWKVCPP_DLL=str(DLL))
    from rwkv_ssd.runtime.native_plan import create_native_plan, verify_native_plan_binding

    plan = create_native_plan(FULL, PACK, OUT / 'rwkv7-g1d-0.1b.plan')
    metadata = verify_native_plan_binding(plan, PACK)
    identities = (FULL, PACK / 'manifest.json', PACK / 'meta.json', PACK / 'weights.bin', DLL, plan,
                  ROOT / 'rwkv_ssd/runtime/native_plan.py', pair.Path(pair.__file__), pair.Path(__file__))
    write('protocol.json', {'identity': {x.relative_to(ROOT).as_posix(): pair.digest(x) for x in identities},
                           'plan_metadata': metadata, 'prompts': PROMPTS, 'tokens_per_prompt': 4,
                           'configuration': 'CPU native layer streaming, 4 threads, BF16 pack',
                           'test': 'Exact token, final logit and final state equality per prompt; no time comparison.'})
    pair.PACK = PACK
    rows = []
    for n, prompt in enumerate(PROMPTS):
        pair.PROMPT = prompt
        options = [('metadata_plan', plan), ('full_checkpoint', FULL)]
        if n % 2:
            options.reverse()
        records = [pair.run(label, source) for label, source in options]
        rows.append({'prompt': prompt, 'records': records,
                     'both_paths_active': all(r['native_layer_streaming'] for r in records),
                     'four_tokens_both': all(len(r['token_ids']) == 4 for r in records),
                     'exact_parity': {key: records[0][key] == records[1][key] for key in
                                      ('token_ids', 'logits_sha256', 'state_shape', 'state_sha256')}})
    passed = all(r['both_paths_active'] and r['four_tokens_both'] and all(r['exact_parity'].values()) for r in rows)
    write('results.json', {'rows': rows, 'all_passed': passed, 'plan_bytes': plan.stat().st_size,
                         'native_checkpoint_bytes': FULL.stat().st_size,
                         'weight_payload_bytes': (PACK / 'weights.bin').stat().st_size,
                         'platform': sys.platform, 'scope': 'Second model/codec on same Windows host and native backend.'})
    print('All checks passed:', passed)
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
