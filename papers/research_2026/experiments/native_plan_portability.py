"""Run the frozen 0.1B plan parity prompts from an extracted runtime source tree."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def probe(root, pack, selected, prompt, library, tokens):
    for name in tuple(os.environ):
        if name.startswith('RWKV'):
            del os.environ[name]
    os.environ.update({
        'RWKVCPP_ROOT': str(root / 'backends/rwkvcpp_ref'), 'RWKVCPP_DLL': str(library),
        'RWKV_CPU_THREADS': '4', 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4',
        'OPENBLAS_NUM_THREADS': '4', 'RWKV_PROMOTE_FULL_Z': '0', 'RWKVCPP_NATIVE_U8': '0',
        'RWKVCPP_NATIVE_U8_PACKED_ONLY': '0', 'RWKVCPP_LAYER_CACHE_BYTES': '0',
    })
    sys.path.insert(0, str(root))
    from rwkv_ssd.runtime.config import EngineConfig
    from rwkv_ssd.runtime.engine import InferenceEngine
    import rwkv_ssd

    if not Path(rwkv_ssd.__file__).resolve().is_relative_to(root):
        raise ValueError('Wrong runtime source imported')
    with InferenceEngine(EngineConfig(
        pack_dir=pack, checkpoint_path=str(selected), backend='rwkvcpp', device='cpu',
        mode='streaming', max_tokens=tokens, greedy=True, cache_format='none',
        decode_disk_cache='0', prefetch_enabled=False,
    )) as engine:
        start = time.perf_counter()
        ids = engine.generate_tokens(prompt)
        logits, state = engine.backend.probe_logits(), engine.backend._state
        return {
            'seconds': time.perf_counter() - start, 'token_ids': ids,
            'path_active': engine.backend._native_layer_streaming_active(),
            'logits_sha256': hashlib.sha256(logits.tobytes()).hexdigest(),
            'state_sha256': hashlib.sha256(state.tobytes()).hexdigest(),
            'state_shape': list(state.shape),
        }


def run(root, inputs, library, evidence, reference, windows):
    pack = inputs / 'pack'
    plan, full = inputs / 'rwkv7-g1d-0.1b.plan', inputs / 'rwkv7-g1d-0.1b-20260129-ctx8192-FP16.bin'
    source = root / 'SOURCE-IDENTITY.json'
    p = json.loads(reference.read_bytes())
    w = json.loads(windows.read_bytes())
    watched = {
        plan: 'papers/research_2026/evidence/2026-11-25-native-plan-small/' + plan.name,
        full: 'test_model/' + full.name,
        **{pack / name: 'test_model/runtime_pack/' + name
           for name in ('manifest.json', 'meta.json', 'weights.bin')},
    }
    for file, name in watched.items():
        if digest(file) != p['identity'][name]:
            raise ValueError(f'Input does not match frozen Windows study: {name}')
    with (evidence / 'execution-protocol.json').open('x', encoding='utf-8') as writer:
        json.dump({
            'platform': platform.platform(), 'python': sys.version, 'executable': sys.executable,
            'library_sha256': digest(library), 'source_identity_sha256': digest(source),
            'reference_protocol_sha256': digest(reference), 'windows_results_sha256': digest(windows),
            'model_identities': {file.name: p['identity'][name] for file, name in watched.items()},
            'prompts': p['prompts'], 'tokens_per_prompt': p['tokens_per_prompt'],
            'scope': 'Clean Linux/WSL filesystem with matching Windows study model inputs, on the same physical computer. No timing comparison.',
        }, writer, indent=2)
    fields = ('token_ids', 'logits_sha256', 'state_sha256', 'state_shape')
    passed = True
    with (evidence / 'raw.jsonl').open('x', encoding='utf-8') as writer:
        for index, prompt in enumerate(p['prompts']):
            order = [('plan', plan), ('checkpoint', full)]
            if index % 2:
                order.reverse()
            records = {key: probe(root, pack, path, prompt, library, p['tokens_per_prompt'])
                       for key, path in order}
            expected = next(record for record in w['rows'][index]['records']
                            if record['condition'] == 'metadata_plan')
            exact = {field: records['plan'][field] == records['checkpoint'][field] for field in fields}
            cross_platform = {field: records['plan'][field] == expected[field] for field in fields}
            valid = all(exact.values()) and all(result['path_active'] and
                    len(result['token_ids']) == p['tokens_per_prompt'] for result in records.values())
            passed &= valid
            writer.write(json.dumps({'prompt': prompt, 'order': [key for key, _ in order],
                                     'records': records, 'exact_linux_parity': exact,
                                     'windows_to_linux_parity': cross_platform, 'valid': valid}) + '\n')
            writer.flush()
            print(index, valid, cross_platform, flush=True)
    return 0 if passed else 1


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ('root', 'inputs', 'library', 'evidence', 'reference', 'windows'):
        ap.add_argument('--' + arg, required=True, type=lambda value: Path(value).resolve())
    raise SystemExit(run(**vars(ap.parse_args())))
