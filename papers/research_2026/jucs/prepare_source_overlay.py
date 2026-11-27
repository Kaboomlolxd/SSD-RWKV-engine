"""Capture study source changes anchored to the current engine checkout."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[3]
PAPER = Path('papers/research_2026')
NATIVE = Path('backends/rwkvcpp_ref')
CONTENT = (
    'app/serve.py', 'app/shared_queue.py', 'app/worker_pool.py',
    'rwkv_ssd/backends/capabilities.py', 'rwkv_ssd/backends/rwkvcpp.py',
    'rwkv_ssd/runtime/engine.py', 'rwkv_ssd/runtime/manifest.py',
    'rwkv_ssd/runtime/io_cold.py', 'rwkv_ssd/runtime/native_plan.py', 'rwkv_ssd/runtime/pack_codec.py',
    'rwkv_ssd/tools/pack_runtime.py', 'tests/test_shared_queue.py', 'docs/SHARED_HTTP.md',
    'rwkv_ssd/runtime/weight_provider.py', 'rwkv_ssd/runtime/packed_embedding.py',
    'docs/NATIVE_ROW_EMBEDDING.md', 'tests/test_packed_embedding.py', 'tests/test_rwkvcpp_packed_head.py',
    'rwkv_ssd/runtime/token_prefix.py', 'rwkv_ssd/runtime/state_cache.py',
    'rwkv_ssd/runtime/state_disk_cache.py', 'rwkv_ssd/runtime/weight_store.py',
    'docs/NATIVE_PREFIX_CACHE.md',
)
README = """# SSD-RWKV study source overlay

This local source artifact records engine files that changed for the studies.
It is anchored to the main and submodule commits in `source-identity.json`.
Start in a fresh checkout at those commits and initialize submodules. Copy
the files under `overlay/` to their matching checkout locations. For the
native plan build, apply the plan patch inside the rwkv.cpp submodule. For
the allocation-guard candidate, apply the guard patch after the plan patch.
See the companion evidence and build commands for artifact-specific source
differences. A Windows compiler, Python dependencies and model inputs are
separate prerequisites. This archive includes no model weights or binaries.

The current overlay supports native grouped-U8 embedding row lookup and
captures token-safe system prefixes in the ordinary native prefill sweep.
To reproduce an earlier trial with its exact source,
apply the files in the matching study folder under `historical/`
over the current overlay. Use the frozen protocols for source and DLL hashes.
Licenses in the archive scope the source files. Use the current repository
and submodule licenses for their remaining files.
"""


def git(cwd, *args):
    return subprocess.check_output(['git', '-C', str(cwd), *args]).strip()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def build(output, prior):
    root_commit = git(ROOT, 'rev-parse', 'HEAD').decode('ascii')
    changed = set(git(ROOT, 'diff', '--name-only', 'HEAD', '--', 'app', 'rwkv_ssd').decode().splitlines())
    if not changed <= set(CONTENT) | {NATIVE.as_posix()}:
        raise ValueError(f'Modified runtime files missing from overlay: {changed - set(CONTENT)}')
    native_files = set(git(ROOT / NATIVE, 'diff', '--name-only', 'HEAD').decode().splitlines())
    if native_files != {'rwkv.cpp', 'rwkv_file_format.inc', 'rwkv_model_loading.inc'}:
        raise ValueError(f'Unexpected native source diff: {native_files}')
    members = {f'overlay/{name}': (ROOT / name).read_bytes() for name in CONTENT}
    for path in ('LICENSE', 'NOTICE', *(NATIVE / name for name in ('LICENSE',))):
        members[str(path).replace('\\', '/')] = (ROOT / path).read_bytes()
    for relative in ('2026-11-25-native-plan/rwkvcpp-native-plan.patch',
                     '2026-11-25-native-commit-budget/rwkvcpp-allocation-guard.patch'):
        members['patches/' + Path(relative).name] = (ROOT / PAPER / 'evidence' / relative).read_bytes()
    study_hashes = {}
    for study in ('http-shared-trace-v2', 'http-queue-control', 'generation-io-v2', 'native-row-embedding',
                  'native-embedding-context', 'native-plan-pack-rebuild', 'native-prefix-single-sweep/small',
                  'native-prefix-single-sweep/large'):
        protocol = ROOT / PAPER / f'evidence/2026-11-25-{study}/protocol.json'
        raw = protocol.read_bytes()
        study_hashes[study] = sha(raw)
        record = json.loads(raw)
        for name, wanted in record.get('identity', record.get('inputs_sha256', {})).items():
            digest = wanted['sha256'] if isinstance(wanted, dict) else wanted
            name = name.replace('\\', '/')
            if '/rwkv_ssd/' in name:
                name = 'rwkv_ssd/' + name.rsplit('/rwkv_ssd/', 1)[1]
            if not name.startswith(('app/', 'rwkv_ssd/')) or sha((ROOT / name).read_bytes()) == digest:
                continue
            with zipfile.ZipFile(prior) as baseline:
                candidates = [f'historical/{study}/{name}', f'overlay/{name}']
                archived = next((data for p in candidates if p in baseline.namelist()
                                 and sha(data := baseline.read(p)) == digest), None)
            if archived is None:
                fallback = subprocess.run(['git', 'show', f'HEAD:{name}'], cwd=ROOT, capture_output=True)
                if fallback.returncode == 0:
                    lf = fallback.stdout.replace(b'\r\n', b'\n')
                    candidates = (fallback.stdout, lf, lf.replace(b'\n', b'\r\n'))
                    archived = next((data for data in candidates if sha(data) == digest), None)
            if archived is None:
                raise ValueError(f'Frozen source not found for {study}: {name}')
            members[f'historical/{study}/{name}'] = archived
    members['START_HERE.md'] = README.encode()
    metadata = {
        'base_commit': root_commit,
        'submodule_heads': {p: git(ROOT / p, 'rev-parse', 'HEAD').decode('ascii') for p in
                            ('backends/rwkvcpp_ref', 'backends/rwkvcpp_ref/ggml', 'test_model/ChatRWKV')},
        'native_source_sha256': {name: sha((ROOT / NATIVE / name).read_bytes()) for name in sorted(native_files)},
        'study_protocol_sha256': study_hashes,
        'file_sha256': {name: sha(data) for name, data in members.items()},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'x', zipfile.ZIP_DEFLATED) as f:
        for name, data in sorted(members.items()):
            f.writestr(name, data)
        f.writestr('source-identity.json', json.dumps(metadata, indent=2) + '\n')
    with zipfile.ZipFile(output) as f:
        for name, digest in metadata['file_sha256'].items():
            if sha(f.read(name)) != digest:
                raise ValueError(f'Archive verification failed: {name}')
    print(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / PAPER / 'release/2026-11-25-engine-v4/engine-source-overlay.zip')
    parser.add_argument('--prior', type=Path, default=ROOT / PAPER / 'release/2026-11-25-engine-v3/engine-source-overlay.zip')
    args = parser.parse_args()
    build(args.out, args.prior)
