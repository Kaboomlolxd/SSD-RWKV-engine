"""Compare the final numerical outputs of the frozen Windows and Fedora plan probes."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def write(path, value):
    with path.open('x', encoding='utf-8') as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write('\n')


def prepare(out, windows, fedora):
    reference = json.loads((windows / 'protocol.json').read_bytes())
    w = json.loads((windows / 'results.json').read_bytes())
    f = json.loads((fedora / 'execution-protocol.json').read_bytes())
    f_rows = [json.loads(line) for line in (fedora / 'raw.jsonl').read_bytes().splitlines()]
    prompts = reference['prompts']
    if (not w['all_passed'] or f['reference_protocol_sha256'] != digest(windows / 'protocol.json')
            or f['windows_results_sha256'] != digest(windows / 'results.json')
            or len(prompts) != len(w['rows']) or len(prompts) != len(f_rows)
            or any(not r['valid'] or not r['windows_to_linux_parity']['token_ids'] for r in f_rows)
            or [r['prompt'] for r in w['rows']] != prompts or [r['prompt'] for r in f_rows] != prompts):
        raise ValueError('Historical evidence is not the same passing prompt cohort')
    signatures = {
        'windows': [next(r for r in row['records'] if r['condition'] == 'metadata_plan') for row in w['rows']],
        'fedora': [row['records']['plan'] for row in f_rows],
    }
    out.mkdir(parents=True, exist_ok=False)
    write(out / 'protocol.json', {
        'runner_sha256': digest(Path(__file__)),
        'prompts': prompts, 'tokens_per_prompt': reference['tokens_per_prompt'],
        'source_identity_sha256': f['source_identity_sha256'],
        'libraries_sha256': {'windows': reference['identity']['tmp/native-commit-build/bin/librwkv.dll'],
                             'fedora': f['library_sha256']},
        'input_sha256': {n: d for n, d in f['model_identities'].items() if not n.endswith('-FP16.bin')},
        'historic_sha256': {'windows_protocol': digest(windows / 'protocol.json'),
                            'windows_results': digest(windows / 'results.json'),
                            'fedora_protocol': digest(fedora / 'execution-protocol.json'),
                            'fedora_raw': digest(fedora / 'raw.jsonl')},
        'historic_signatures': {os_name: [{k: r[k] for k in ('token_ids', 'logits_sha256', 'state_sha256')}
                                         for r in rows] for os_name, rows in signatures.items()},
        'analysis': 'All values and differences finite. Report maximum and RMS absolute difference, '
                    'relative L2, bitwise matching fraction, logit top-one and margin, and greedy output equality. '
                    'Require exact historical signatures to attribute differences to the recorded comparison.',
        'scope': 'Same physical host. Compare two complete platform stacks, not isolated OS effects. '
                 'Final logits and state for three short prompts; no portability tolerance or timing claim.',
    })


def run(out, system, source, pack, plan, library):
    protocol = out / 'protocol.json'
    p = json.loads(protocol.read_bytes())
    identity = source / 'SOURCE-IDENTITY.json'
    if (digest(Path(__file__)) != p['runner_sha256'] or digest(identity) != p['source_identity_sha256']
            or digest(library) != p['libraries_sha256'][system]
            or platform.system() != {'windows': 'Windows', 'fedora': 'Linux'}[system]):
        raise ValueError('Wrong runner, source, platform or native library')
    for name, expected in json.loads(identity.read_bytes())['files_sha256'].items():
        if digest(source / name) != expected:
            raise ValueError(f'Standalone source changed: {name}')
    for path in (plan, *(pack / name for name in ('manifest.json', 'meta.json', 'weights.bin'))):
        if digest(path) != p['input_sha256'][path.name]:
            raise ValueError(f'Model input changed: {path.name}')
    for key in tuple(os.environ):
        if key.startswith('RWKV') or key in {'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'}:
            del os.environ[key]
    os.environ.update(RWKVCPP_ROOT=str(source / 'backends/rwkvcpp_ref'), RWKVCPP_DLL=str(library),
                      RWKV_CPU_THREADS='4', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                      RWKV_PROMOTE_FULL_Z='0', RWKVCPP_NATIVE_U8='0', RWKVCPP_NATIVE_U8_PACKED_ONLY='0',
                      RWKVCPP_LAYER_CACHE_BYTES='0')
    if system == 'fedora':
        os.environ['OPENBLAS_NUM_THREADS'] = '4'
    sys.path.insert(0, str(source))
    from rwkv_ssd.runtime.config import EngineConfig
    from rwkv_ssd.runtime.engine import InferenceEngine
    import rwkv_ssd.backends.rwkvcpp as native
    import numpy as np
    import torch

    if not Path(native.__file__).resolve().is_relative_to(source):
        raise ValueError('Unexpected native backend module')
    folder = out / system
    folder.mkdir(exist_ok=False)
    with (folder / 'raw.jsonl').open('x', encoding='utf-8') as log:
        for i, prompt in enumerate(p['prompts']):
            with InferenceEngine(EngineConfig(
                pack_dir=pack, checkpoint_path=str(plan), backend='rwkvcpp', device='cpu',
                mode='streaming', max_tokens=p['tokens_per_prompt'], greedy=True, cache_format='none',
                decode_disk_cache='0', prefetch_enabled=False,
            )) as engine:
                tokens = engine.generate_tokens(prompt)
                backend = engine.backend
                row = {'index': i, 'token_ids': tokens, 'streaming': backend._native_layer_streaming_active()}
                for kind, value in (('logits', backend.probe_logits()), ('state', backend._state)):
                    arr = np.asarray(value)
                    if arr.dtype != np.dtype('<f4') or not np.isfinite(arr).all():
                        raise ValueError(f'Bad {kind} in {system}/{i}: {arr.dtype} {arr.shape}')
                    raw = arr.tobytes(order='C')
                    with (folder / f'{i}-{kind}.f32').open('xb') as file:
                        file.write(raw)
                    row[kind + '_sha256'] = hashlib.sha256(raw).hexdigest()
                    row[kind + '_shape'] = list(arr.shape)
                log.write(json.dumps(row, allow_nan=False) + '\n')
                log.flush()
                print(system, i, row['streaming'], tokens, flush=True)
    write(folder / 'run.json', {'system': system, 'platform': platform.platform(), 'python': sys.version,
                                'numpy': np.__version__, 'torch': torch.__version__,
                                'library_sha256': digest(library), 'source_identity_sha256': digest(identity),
                                'protocol_sha256': digest(protocol), 'raw_sha256': digest(folder / 'raw.jsonl')})


def audit(out):
    import numpy as np

    p = json.loads((out / 'protocol.json').read_bytes())
    systems = ('windows', 'fedora')
    rows = []
    raw = {}
    for system in systems:
        folder = out / system
        run = json.loads((folder / 'run.json').read_bytes())
        if (run['raw_sha256'] != digest(folder / 'raw.jsonl') or run['system'] != system
                or run['protocol_sha256'] != digest(out / 'protocol.json')
                or run['source_identity_sha256'] != p['source_identity_sha256']
                or run['library_sha256'] != p['libraries_sha256'][system]):
            raise ValueError(f'Raw run identity mismatch: {system}')
        raw[system] = [json.loads(line) for line in (folder / 'raw.jsonl').read_bytes().splitlines()]
        if len(raw[system]) != len(p['prompts']):
            raise ValueError(f'Incomplete run: {system}')
    for i, prompt in enumerate(p['prompts']):
        records = [raw[s][i] for s in systems]
        row = {'prompt_index': i, 'prompt': prompt, 'tokens_equal': records[0]['token_ids'] == records[1]['token_ids'],
               'historical_exact': {s: all(r[k] == v for k, v in p['historic_signatures'][s][i].items())
                                    for s, r in zip(systems, records, strict=True)}}
        if not all(r['streaming'] and r['index'] == i and len(r['token_ids']) == p['tokens_per_prompt'] for r in records):
            raise ValueError(f'Wrong path, index or token count: {i}')
        for kind in ('logits', 'state'):
            arrays = []
            for system, r in zip(systems, records, strict=True):
                path = out / system / f'{i}-{kind}.f32'
                if digest(path) != r[kind + '_sha256']:
                    raise ValueError(f'Array digest mismatch: {path}')
                arrays.append(np.fromfile(path, dtype='<f4').reshape(r[kind + '_shape']))
            a, b = arrays
            if a.shape != b.shape or not a.size or not all(np.isfinite(v).all() for v in arrays):
                raise ValueError(f'Non-finite values or incompatible shape: {kind}/{i}')
            delta = a.astype('f8') - b.astype('f8')
            norm = np.linalg.norm(a.astype('f8'))
            row[kind] = {'count': int(a.size), 'max_abs': float(np.max(np.abs(delta))),
                         'rms': float(np.sqrt(np.mean(delta ** 2))),
                         'relative_l2': float(np.linalg.norm(delta) / norm) if norm else None,
                         'bitwise_equal_fraction': float(np.mean(a.view('<u4') == b.view('<u4')))}
            if kind == 'logits':
                if a.ndim != 1:
                    raise ValueError('Expected one final logit vector')
                row[kind]['top_one'] = {s: int(v.argmax()) for s, v in zip(systems, arrays, strict=True)}
                row[kind]['top_two_margin'] = {s: float(np.diff(np.sort(np.partition(v, -2)[-2:]).astype('f8'))[0])
                                              for s, v in zip(systems, arrays, strict=True)}
        rows.append(row)
    result = {'protocol_sha256': digest(out / 'protocol.json'), 'rows': rows, 'scope': p['scope'],
              'all_historical_signatures_exact': all(all(r['historical_exact'].values()) for r in rows)}
    write(out / 'review-audit.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='action', required=True)
    for name, paths in (('prepare', ('windows', 'fedora')), ('run', ('source', 'pack', 'plan', 'library')),
                        ('audit', ())):
        parser = sub.add_parser(name)
        for flag in ('out', *paths):
            parser.add_argument('--' + flag, required=True, type=lambda s: Path(s).resolve())
        if name == 'run':
            parser.add_argument('--system', required=True, choices=('windows', 'fedora'))
    args = vars(cli.parse_args())
    globals()[args.pop('action')](**args)
