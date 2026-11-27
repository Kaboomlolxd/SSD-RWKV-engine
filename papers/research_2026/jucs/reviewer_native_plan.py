"""Reproduce native plan parity on a locally regenerated pack and FP16 file."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main(args):
    source, pack = args.source, args.pack
    protocol = json.loads(args.protocol.read_bytes())
    source_id = source / 'SOURCE-IDENTITY.json'
    for path, expected in json.loads(source_id.read_bytes())['files_sha256'].items():
        if digest(source / path) != expected:
            raise ValueError(f'Changed source file: {path}')
    payload = digest(pack / 'weights.bin')
    if payload != protocol['identity']['test_model/runtime_pack/weights.bin']:
        raise ValueError('Rebuilt pack weights differ from the 0.1B BF16 protocol')
    if args.output.exists() or args.plan.exists():
        raise FileExistsError('Choose a new plan and result path')
    for name in tuple(os.environ):
        if name.startswith('RWKV'):
            del os.environ[name]
    os.environ.update(RWKVCPP_ROOT=str(source / 'backends/rwkvcpp_ref'), RWKVCPP_DLL=str(args.library),
                      RWKV_CPU_THREADS='4', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
                      RWKV_PROMOTE_FULL_Z='0', RWKVCPP_NATIVE_U8='0', RWKVCPP_NATIVE_U8_PACKED_ONLY='0',
                      RWKVCPP_LAYER_CACHE_BYTES='0')
    sys.path.insert(0, str(source))
    from rwkv_ssd.runtime.config import EngineConfig
    from rwkv_ssd.runtime.engine import InferenceEngine
    from rwkv_ssd.runtime.native_plan import create_native_plan, verify_native_plan_binding
    import rwkv_ssd

    if not Path(rwkv_ssd.__file__).resolve().is_relative_to(source):
        raise ValueError('The runtime import is outside the selected source snapshot')
    plan = create_native_plan(args.checkpoint, pack, args.plan)
    binding = verify_native_plan_binding(plan, pack)
    length = protocol['tokens_per_prompt']

    def invoke(metadata, prompt):
        with InferenceEngine(EngineConfig(
            pack_dir=pack, checkpoint_path=str(metadata), mode='streaming', backend='rwkvcpp', device='cpu',
            max_tokens=length, greedy=True, cache_format='none', decode_disk_cache='0', prefetch_enabled=False,
        )) as engine:
            ids = engine.generate_tokens(prompt)
            native = engine.backend
            return {'native_streaming': native._native_layer_streaming_active(), 'tokens': ids,
                    'logits_sha256': hashlib.sha256(native.probe_logits().tobytes()).hexdigest(),
                    'state_sha256': hashlib.sha256(native._state.tobytes()).hexdigest()}

    rows = []
    for i, prompt in enumerate(protocol['prompts']):
        order = [('plan', plan), ('checkpoint', args.checkpoint)]
        if i % 2:
            order.reverse()
        results = {name: invoke(path, prompt) for name, path in order}
        match = (results['plan'] == results['checkpoint'] and results['plan']['native_streaming']
                 and len(results['plan']['tokens']) == length)
        rows.append({'prompt': prompt, 'order': [name for name, _ in order], 'results': results, 'exact': match})
        print(f'Prompt {i + 1}: exact={match}; tokens={results["plan"]["tokens"]}', flush=True)
    result = {'platform': platform.platform(), 'processor': platform.processor(), 'python': sys.version,
              'script_sha256': digest(Path(__file__)), 'source_identity_sha256': digest(source_id),
              'protocol_sha256': digest(args.protocol), 'library_sha256': digest(args.library),
              'checkpoint_sha256': digest(args.checkpoint), 'checkpoint_bytes': args.checkpoint.stat().st_size,
              'weight_payload_sha256': payload, 'manifest_sha256': digest(pack / 'manifest.json'),
              'plan_sha256': digest(plan), 'plan_metadata': binding, 'rows': rows,
              'all_exact': all(r['exact'] for r in rows)}
    with args.output.open('x', encoding='utf-8') as writer:
        json.dump(result, writer, indent=2, allow_nan=False)
        writer.write('\n')
    return 0 if result['all_exact'] else 1


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for option in ('source', 'protocol', 'pack', 'checkpoint', 'library', 'plan', 'output'):
        cli.add_argument('--' + option, type=lambda raw: Path(raw).resolve(), required=True)
    raise SystemExit(main(cli.parse_args()))
