"""Counterbalanced native timing of disabled, cold and warm exact prefix reuse."""
from __future__ import annotations

import argparse
import hashlib
from itertools import permutations
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from time import perf_counter

import native_prefix_replay as replay

ROOT, MODELS, base = replay.ROOT, replay.MODELS, replay.base
ARMS = ('plain', 'cold', 'warm')
WORKLOAD = ('repeated_context', 'second_question')
KEYS = ('manifest.json', 'meta.json', 'quality_certificate.json')
SEED = 804812


def cases(model):
    # All six permutations on the smaller checkpoint; each arm occurs once
    # per position on the larger checkpoint. Alternate the target question.
    options = list(permutations(ARMS)) if model == 'small' else [
        ARMS[i:] + ARMS[:i] for i in range(len(ARMS))
    ]
    random.Random(SEED).shuffle(options)
    return [{'round': i, 'target': WORKLOAD[i % 2], 'prime': WORKLOAD[(i + 1) % 2], 'order': list(arms)}
            for i, arms in enumerate(options)]


def prepare(out, stage, model):
    pack, plan = MODELS[model]
    paths = [Path(__file__), Path(replay.__file__), Path(base.__file__),
             Path(__file__).with_name('practical_deployment.py'), replay.TOKENIZER, replay.VOCAB, plan,
             base.LIB, *(pack / file for file in KEYS if (pack / file).exists())]
    paths.extend(stage / 'rwkv_ssd' / file for file in (
        'backends/rwkvcpp.py', 'runtime/engine.py', 'runtime/token_prefix.py', 'runtime/packed_embedding.py',
        'runtime/state_cache.py', 'runtime/weight_provider.py', 'runtime/pack_codec.py', 'runtime/native_plan.py',
    ))
    expected = json.loads((pack / 'manifest.json').read_bytes())['meta'].get('weights_sha256')
    if not expected:
        expected = json.loads((plan.parent / 'protocol.json').read_bytes())['identity'][
            (pack / 'weights.bin').relative_to(ROOT).as_posix()]
    out.mkdir(parents=True, exist_ok=False)
    base.write(out / 'protocol.json', {
        'model': model, 'platform': platform.platform(), 'python': sys.version, 'stage': str(stage),
        'identities': {str(p.resolve()): base.sha(p) for p in paths}, 'weights_sha256': expected,
        'pack': str(pack), 'plan': str(plan), 'native_library': str(base.LIB),
        'environment': {**base.ENV, 'RWKVCPP_NATIVE_ROW_EMBEDDING': '1',
                        'RWKVCPP_NATIVE_LAYER_PACKED_HEAD': '1'},
        'rounds': cases(model), 'prompts': {label: replay.PROMPTS[label] for label in WORKLOAD},
        'warmup': replay.PROMPTS['empty_suffix'], 'generated_tokens': 2, 'order_seed': SEED,
        'scope': 'Fresh process per round. Same two-token request in each arm. Warm state primed '
                 'with the other question outside the timed requests; cold cache starts empty. '
                 '64-bit Windows, one CPU host, warmed process and filesystem, no HTTP. '
                 'The timed request includes tokenization, lookup, prefill and decode; warm priming and '
                 'startup are separate. Logical provider bytes are not device reads. '
                 'Process peak counters are cumulative, not per-arm memory attribution.',
    })


def child(out, index):
    p = json.loads((out / 'protocol.json').read_bytes())
    trial = p['rounds'][index]
    for name in tuple(os.environ):
        if name.startswith('RWKV'):
            del os.environ[name]
    os.environ.update(p['environment'], RWKVCPP_DLL=p['native_library'],
                      RWKVCPP_ROOT=str(ROOT / 'backends/rwkvcpp_ref'))
    sys.path.insert(0, p['stage'])
    from rwkv_ssd.runtime.config import EngineConfig
    from rwkv_ssd.runtime.engine import InferenceEngine
    from rwkv_ssd.runtime.state_cache import PrefixStateCache
    from rwkv_ssd.runtime.token_prefix import reusable_prefix_length
    from practical_deployment import memory
    import rwkv_ssd.backends.rwkvcpp as module

    if not Path(module.__file__).resolve().is_relative_to(p['stage']):
        raise RuntimeError('wrong source tree imported')
    start = perf_counter()
    with InferenceEngine(EngineConfig(
        pack_dir=Path(p['pack']), checkpoint_path=p['plan'], mode='streaming', backend='rwkvcpp',
        device='cpu', max_tokens=p['generated_tokens'], greedy=True, cache_format='none',
        decode_disk_cache='0', prefetch_enabled=False, state_cache=False,
    )) as engine:
        load_s = perf_counter() - start
        backend = engine.backend
        if not backend._native_layer_streaming_active():
            raise RuntimeError('unexpected backend')

        def request(text, cache):
            prefix, suffix = text
            engine.config.system_prefix, engine._prefix_cache = prefix, cache
            full = backend._encode_fn(prefix + suffix)
            n = reusable_prefix_length(full, backend._encode_fn(prefix))
            marks = []
            started = perf_counter()
            ids = engine.generate_tokens(suffix, token_callback=lambda *_: marks.append(perf_counter() - started))
            elapsed = perf_counter() - started
            return {
                'tokens': ids, 'prompt_ids': full, 'safe_prefix_tokens': n,
                'last_logits_sha256': hashlib.sha256(backend._last_logits.tobytes()).hexdigest(),
                'last_state_sha256': hashlib.sha256(backend._state.tobytes()).hexdigest(),
                'provider_bytes': engine.metrics.streamed_bytes,
                'cache_hit': engine.metrics.state_cache_hit, 'first_token_s': marks[0],
                'request_s': elapsed, 'prefill_s': engine.metrics.prefill_wall_s, 'memory': memory(),
                'cache_state_bytes': sum(entry.external_state.nbytes for entry in cache._entries.values())
                                     if cache is not None else 0,
            }

        warm_cache = PrefixStateCache(max_entries=1)
        print('TRIAL ' + json.dumps({'phase': 'load', 'seconds': load_s, 'memory': memory()}), flush=True)
        for phase, label, data, cache in (
            ('warmup', 'warmup', p['warmup'], None),
            ('prime', trial['prime'], p['prompts'][trial['prime']], warm_cache),
        ):
            print('TRIAL ' + json.dumps({'phase': phase, 'label': label, **request(data, cache)}, allow_nan=False),
                  flush=True)
        for arm in trial['order']:
            cache = warm_cache if arm == 'warm' else (PrefixStateCache(max_entries=1) if arm == 'cold' else None)
            print('TRIAL ' + json.dumps({'phase': arm, 'label': trial['target'],
                                         **request(p['prompts'][trial['target']], cache)}, allow_nan=False), flush=True)


def run(out):
    p = json.loads((out / 'protocol.json').read_bytes())
    if p['rounds'] != cases(p['model']):
        raise ValueError('frozen order differs')
    for name, digest in p['identities'].items():
        if base.sha(Path(name)) != digest:
            raise ValueError(f'frozen input changed: {name}')
    if base.sha(Path(p['pack']) / 'weights.bin') != p['weights_sha256']:
        raise ValueError('frozen payload changed')
    for trial in p['rounds']:
        index = trial['round']
        dest = out / f'round-{index}.log'
        with dest.open('xb') as stream:
            result = subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), 'child',
                                     '--out', str(out), '--round', str(index)],
                                    cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=1200)
        base.write(out / f'round-{index}.json', {
            'round': index, 'returncode': result.returncode, 'log_sha256': base.sha(dest),
            'events': [json.loads(line[6:]) for line in dest.read_bytes().splitlines() if line.startswith(b'TRIAL ')],
        })
        print(f'{p["model"]} round {index}: {result.returncode}', flush=True)
        if result.returncode:
            raise RuntimeError(f'native child exited with {result.returncode}; see {dest}')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('prepare', 'run', 'child'))
    cli.add_argument('--out', required=True, type=lambda s: Path(s).resolve())
    cli.add_argument('--stage', type=lambda s: Path(s).resolve())
    cli.add_argument('--model', choices=MODELS)
    cli.add_argument('--round', type=int)
    args = cli.parse_args()
    if args.action == 'prepare':
        if args.stage is None or args.model is None:
            cli.error('prepare needs --stage and --model')
        prepare(args.out, args.stage, args.model)
    elif args.action == 'run':
        run(args.out)
    else:
        child(args.out, args.round)
