"""Replay plain, cold and warm RWKV-7 native requests with an exact token prefix."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import native_row_embedding as base
from review_prefix_tokenization import TOKENIZER, VOCAB

ROOT = base.ROOT
SMALL = (
    ROOT / 'test_model/runtime_pack',
    ROOT / 'papers/research_2026/evidence/2026-11-25-native-plan-small/rwkv7-g1d-0.1b.plan',
)
MODELS = {'small': SMALL, 'large': (base.PACK, base.PLAN)}
PARAGRAPH = (
    'The following records describe a controlled experiment. '
    'Identify the fixed conditions, summarize the observed effects, '
    'and distinguish measurements from hypotheses.\n'
)
PROMPTS = {
    'repeated_context': (PARAGRAPH * 3 + 'Question: ', 'Explain the purpose of the control.'),
    'second_question': (PARAGRAPH * 3 + 'Question: ', 'Describe why the result could differ on another host.'),
    'empty_suffix': ('Summarize the evidence in clear language.', ''),
    'no_common_ids': ('hel', 'lo, world!'),
}
# Warm the shared prefix with a different question. The accepted split must
# also work for a prefix-only request and a merge without a common token.
SCHEDULE = (
    ('warmup', 'empty_suffix'), ('plain', 'repeated_context'), ('cold', 'second_question'),
    ('warm', 'repeated_context'), ('warm', 'second_question'), ('plain', 'second_question'),
    ('plain', 'empty_suffix'), ('cold', 'empty_suffix'), ('warm', 'empty_suffix'),
    ('plain', 'no_common_ids'), ('warm', 'no_common_ids'),
)


def prepare(out, stage, model):
    pack, plan = MODELS[model]
    source = stage / 'rwkv_ssd'
    current = ROOT / 'rwkv_ssd'
    paths = [Path(__file__), Path(base.__file__), TOKENIZER, VOCAB, plan, base.LIB,
             *(path for path in pack.glob('*.json') if path.name in
               ('manifest.json', 'meta.json', 'quality_certificate.json'))]
    for name in ('backends/rwkvcpp.py', 'runtime/token_prefix.py', 'runtime/engine.py',
                 'runtime/state_cache.py', 'runtime/state_disk_cache.py', 'runtime/weight_provider.py'):
        paths.append(source / name)
        if name != 'backends/rwkvcpp.py' and base.sha(source / name) != base.sha(current / name):
            raise ValueError(f'unexpected source overlay difference: {name}')
    pack_manifest = json.loads((pack / 'manifest.json').read_bytes())
    expected = pack_manifest.get('meta', {}).get('weights_sha256')
    if not expected:
        expected = json.loads((plan.parent / 'protocol.json').read_bytes())['identity'][
            (pack / 'weights.bin').relative_to(ROOT).as_posix()]
    out.mkdir(parents=True, exist_ok=False)
    base.write(out / 'protocol.json', {
        'model': model, 'stage': str(stage), 'platform': platform.platform(), 'python': sys.version,
        'checkpoint_plan': str(plan), 'pack': str(pack), 'weights_sha256': expected,
        'library': str(base.LIB), 'inputs_sha256': {str(p.resolve()): base.sha(p) for p in paths},
        'prompts': PROMPTS, 'schedule': SCHEDULE, 'settings': base.ENV,
        'scope': 'A warmed native process, one model, in-memory prefix states, three greedy generated tokens. '
                 'The same engine source and pack are used for cache disabled, cold and warm requests. '
                 'Times from fixed-order mechanism replay are descriptive.',
    })


def run(out):
    p = json.loads((out / 'protocol.json').read_bytes())
    pack, plan = Path(p['pack']), Path(p['checkpoint_plan'])
    if (out / 'raw.jsonl').exists():
        raise FileExistsError(out / 'raw.jsonl')
    for name, expected in p['inputs_sha256'].items():
        if base.sha(Path(name)) != expected:
            raise ValueError(f'input changed: {name}')
    if base.sha(pack / 'weights.bin') != p['weights_sha256']:
        raise ValueError('weight payload differs from the protocol')
    for name in tuple(os.environ):
        if name.startswith('RWKV'):
            del os.environ[name]
    os.environ.update(base.ENV, RWKVCPP_DLL=p['library'], RWKVCPP_ROOT=str(ROOT / 'backends/rwkvcpp_ref'),
                      RWKVCPP_NATIVE_ROW_EMBEDDING='1', RWKVCPP_NATIVE_LAYER_PACKED_HEAD='1')
    sys.path.insert(0, p['stage'])
    from rwkv_ssd.runtime.config import EngineConfig
    from rwkv_ssd.runtime.engine import InferenceEngine
    from rwkv_ssd.runtime.state_cache import PrefixStateCache
    from rwkv_ssd.runtime.token_prefix import reusable_prefix_length
    import rwkv_ssd.backends.rwkvcpp as backend_module

    if not Path(backend_module.__file__).resolve().is_relative_to(p['stage']):
        raise RuntimeError('staged native backend was not imported')
    cache = PrefixStateCache(max_entries=4)
    with (out / 'raw.jsonl').open('x', encoding='utf8') as stream, InferenceEngine(
        EngineConfig(pack_dir=pack, checkpoint_path=str(plan), mode='streaming', backend='rwkvcpp',
                     device='cpu', max_tokens=3, greedy=True, cache_format='none', decode_disk_cache='0',
                     prefetch_enabled=False, state_cache=False)
    ) as engine:
        backend = engine.backend
        if not backend._native_layer_streaming_active():
            raise RuntimeError('expected native layer streaming')
        for arm, label in p['schedule']:
            system, suffix = p['prompts'][label]
            engine.config.system_prefix = system
            engine._prefix_cache = None if arm in ('plain', 'warmup') else cache
            if arm == 'cold':
                cache.clear()
            full_ids, prefix_ids = backend._encode_fn(system + suffix), backend._encode_fn(system)
            safe = reusable_prefix_length(full_ids, prefix_ids)
            start = time.perf_counter()
            first = []
            ids = engine.generate_tokens(suffix, token_callback=lambda *_: first.append(time.perf_counter() - start))
            elapsed = time.perf_counter() - start
            row = {
                'arm': arm, 'label': label, 'prompt_ids': full_ids, 'safe_prefix_tokens': safe,
                'cache_hit': engine.metrics.state_cache_hit, 'seconds': elapsed, 'first_token_seconds': first[0],
                'prefill_seconds': engine.metrics.prefill_wall_s, 'tokens': ids,
                'provider_bytes': engine.metrics.streamed_bytes,
                'logits_sha256': hashlib.sha256(backend._last_logits.tobytes()).hexdigest(),
                'state_sha256': hashlib.sha256(backend._state.tobytes()).hexdigest(),
            }
            stream.write(json.dumps(row, allow_nan=False) + '\n')
            stream.flush()
            print(arm, label, row['cache_hit'], safe, round(elapsed, 3), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('prepare', 'run'))
    cli.add_argument('--out', type=lambda value: Path(value).resolve(), required=True)
    cli.add_argument('--stage', type=lambda value: Path(value).resolve())
    cli.add_argument('--model', choices=MODELS)
    args = cli.parse_args()
    if args.action == 'prepare':
        if args.stage is None or args.model is None:
            cli.error('prepare requires --stage and --model')
        prepare(args.out, args.stage, args.model)
    else:
        run(args.out)
