"""Freeze and run a new 2.9B pack reconstruction and plan-only replay."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import audit_deployment_metadata as metadata
import native_plan_parity as parity

ROOT = Path(__file__).resolve().parents[3]
CHECKPOINT_URL = (
    'https://huggingface.co/BlinkDL/rwkv7-g1/resolve/'
    '71b1cb540f25fc948691c52934a3775a3b3c3fcc/rwkv7-g1g-2.9b-20260526-ctx8192.pth'
)
CHECKPOINT_SHA = '3d118ed77fe94e63e6fc0a6afd5a4fac49fe70da4e3d9d91b628951bb55dd798'
CHECKPOINT_BYTES = 5_896_273_469
OPTIONS = [
    '--model-family', 'rwkv7', '--pack-codec', 'scale_u8_grouped',
    '--scale-group-size', '32', '--trinity-quality-preset', 'native_safe',
    '--pack-layout', 'layer_grouped', '--trinity-codebook', 'groupwise_kmeans_residual',
    '--trinity-group-size', '128',
]
REFERENCE = metadata.EVIDENCE / 'parity.json'
PLAN = metadata.EVIDENCE / metadata.PLAN


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dump(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def prepare(out, pack, checkpoint, dll):
    if pack.exists() or not checkpoint.is_file() or not dll.is_file():
        raise ValueError('Need a new pack directory, source checkpoint and native library')
    info = metadata.audit(metadata.EVIDENCE, metadata.FROZEN_PACK_METADATA)
    source = [
        Path(__file__).resolve(), Path(metadata.__file__), Path(parity.__file__),
        REFERENCE, PLAN, dll,
        *(ROOT / p for p in ('rwkv_ssd/tools/pack_runtime.py', 'rwkv_ssd/runtime/pack_codec.py',
                             'rwkv_ssd/runtime/native_plan.py', 'rwkv_ssd/runtime/engine.py',
                             'rwkv_ssd/backends/rwkvcpp.py', 'rwkv_ssd/runtime/quality_certificate.py')),
    ]
    out.mkdir(parents=True, exist_ok=False)
    dump(out / 'protocol.json', {
        'question': 'Can the public checkpoint recreate the 2.9B payload and reproduce the plan-only output?',
        'host': platform.platform(), 'python': sys.version,
        'checkpoint_url': CHECKPOINT_URL, 'checkpoint': str(checkpoint),
        'checkpoint_bytes': CHECKPOINT_BYTES, 'checkpoint_sha256': CHECKPOINT_SHA,
        'pack': str(pack), 'library': str(dll), 'packer_options': OPTIONS,
        'input_metadata': info, 'identity': {str(p): digest(p) for p in source},
        'scope': 'Fresh output directory; existing checkout and host. No timing comparison.',
    })


def probe(pack, dll):
    import os

    parity.controlled_environment()
    os.environ['RWKVCPP_DLL'] = str(dll)
    parity.PACK = pack
    result = parity.run('rebuilt_pack_and_plan', pack / PLAN.name)
    print('PROBE ' + json.dumps(result, allow_nan=False), flush=True)


def run(out):
    protocol = json.loads((out / 'protocol.json').read_bytes())
    if (out / 'result.json').exists() or (out / 'packer.log').exists():
        raise FileExistsError('Choose a new evidence and pack directory for each run')
    pack, checkpoint, dll = (Path(protocol[key]) for key in ('pack', 'checkpoint', 'library'))
    record = {'completed': False}
    stage = 'check_inputs'
    try:
        if pack.exists() or protocol['packer_options'] != OPTIONS:
            raise ValueError('Frozen pack location or options differ')
        info = metadata.audit(metadata.EVIDENCE, metadata.FROZEN_PACK_METADATA)
        if info != protocol['input_metadata']:
            raise ValueError('Frozen metadata identity differs')
        for name, want in protocol['identity'].items():
            if digest(Path(name)) != want:
                raise ValueError(f'Frozen input differs: {name}')
        actual_checkpoint = digest(checkpoint)
        record['actual_checkpoint_sha256'] = actual_checkpoint
        if checkpoint.stat().st_size != CHECKPOINT_BYTES or actual_checkpoint != CHECKPOINT_SHA:
            raise ValueError('Source checkpoint identity differs')

        stage = 'pack'
        command = [sys.executable, '-m', 'rwkv_ssd.tools.pack_runtime', '--input', str(checkpoint),
                   '--output', str(pack), *OPTIONS]
        with (out / 'packer.log').open('xb') as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1800)
        stage = 'verify_rebuilt_pack'
        record['rebuilt_manifest_sha256'] = digest(pack / 'manifest.json')
        record['rebuild_audit'] = metadata.audit_rebuilt_pack(info, metadata.FROZEN_PACK_METADATA, pack)
        shutil.copyfile(pack / 'manifest.json', out / 'rebuilt_manifest.json')
        shutil.copyfile(pack / 'meta.json', out / 'rebuilt_meta.json')
        for name in metadata.PACK_FILES:
            shutil.copyfile(metadata.FROZEN_PACK_METADATA / name, pack / name)
        shutil.copyfile(PLAN, pack / PLAN.name)

        stage = 'native_plan_probe'
        with (out / 'native.log').open('xb') as log:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), 'probe',
                            '--pack', str(pack), '--library', str(dll)], cwd=pack,
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)
        records = [line.removeprefix('PROBE ') for line in (out / 'native.log').read_text(
            encoding='utf-8', errors='replace').splitlines() if line.startswith('PROBE ')]
        if len(records) != 1:
            raise ValueError('No unique native output record')
        native = json.loads(records[0])
        record['native'] = native
        baseline = next(row for row in json.loads(REFERENCE.read_bytes())['conditions']
                        if row['condition'] == 'full_checkpoint')
        record['exact_reference_parity'] = all(native[k] == baseline[k] for k in
                                               ('token_ids', 'logits_sha256', 'state_sha256', 'state_shape'))
        if not native['native_layer_streaming'] or not record['exact_reference_parity']:
            raise ValueError('Native streaming parity failed')
        record['completed'] = True
    except Exception as error:
        record.update(failure_stage=stage, error=repr(error))
        raise
    finally:
        for filename in ('packer.log', 'native.log'):
            path = out / filename
            if path.is_file():
                record[filename + '_sha256'] = digest(path)
        dump(out / 'result.json', record)
        print(json.dumps(record, indent=2), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('prepare', 'run', 'probe'))
    for name in ('out', 'pack', 'checkpoint', 'library'):
        cli.add_argument('--' + name, type=lambda value: Path(value).resolve())
    args = cli.parse_args()
    required = {'prepare': ('out', 'pack', 'checkpoint', 'library'),
                'run': ('out',), 'probe': ('pack', 'library')}
    if any(getattr(args, name) is None for name in required[args.action]):
        cli.error(args.action + ' requires ' + ', '.join('--' + name for name in required[args.action]))
    if args.action == 'prepare':
        prepare(args.out, args.pack, args.checkpoint, args.library)
    elif args.action == 'run':
        run(args.out)
    else:
        probe(args.pack, args.library)
