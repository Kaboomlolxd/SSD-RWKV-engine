"""Make the reviewed runtime buildable without access to its fork or Git history."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[3]
NATIVE = Path('backends/rwkvcpp_ref')
GGML = NATIVE / 'ggml'
PAPER = ROOT / 'papers/research_2026'
ENGINE_PATHS = ('LICENSE', 'NOTICE', 'README.md', 'ENGINE.md', 'pyproject.toml',
                'requirements.txt', 'rwkv_ssd', 'app')
NATIVE_PATHS = ('LICENSE', 'README.md', 'CMakeLists.txt', 'python',
                'rwkv.cpp', 'rwkv.h', 'rwkv_error_handling.inc', 'rwkv_eval.inc',
                'rwkv_file_format.inc', 'rwkv_graph.inc', 'rwkv_layer.inc',
                'rwkv_model_loading.inc', 'rwkv_native_u8.inc', 'rwkv_operators.inc',
                'rwkv_operators_wkv_v7.inc', 'rwkv_quantize.inc', 'rwkv_utilities.inc')
GGML_PATHS = ('AUTHORS', 'LICENSE', 'CMakeLists.txt', 'README.md', 'cmake',
              'ggml.pc.in', 'include', 'src')
PLAN_PATCH = PAPER / 'evidence/2026-11-25-native-plan/rwkvcpp-native-plan.patch'
GUARD_PATCH = PAPER / 'evidence/2026-11-25-native-commit-budget/rwkvcpp-allocation-guard.patch'
BINARIES = {'.dll', '.so', '.dylib', '.pyd', '.bin', '.pt', '.pth', '.safetensors'}
README = """# SSD-RWKV research runtime source

This source snapshot contains the runtime at the disclosed source commits,
the research overlay, rwkv.cpp and its pinned ggml source. It can be built
without initializing submodules or accessing the author's native fork.
Model weights, study results, compiler, Python dependencies, and binaries
are separate. Get the study protocols and model identities from the
companion review archive. Only the rwkv.cpp backend is covered by this
standalone snapshot; the ChatRWKV experiments use their own submodule.
See the license and notice files at the root and in the native directories.

From this directory, build the native CPU library:

    cmake -S backends/rwkvcpp_ref -B build-research -DCMAKE_BUILD_TYPE=Release -DRWKV_STANDALONE=ON -DRWKV_NATIVE=ON -DRWKV_LTO=OFF
    cmake --build build-research --config Release --parallel 2

Use Python with the engine dependencies installed and set RWKVCPP_DLL to
the absolute path of the built librwkv.so or librwkv.dll (the path depends on
the generator). For the Python wrapper, run at the snapshot root or set
RWKVCPP_ROOT to its backends/rwkvcpp_ref directory.

The native source as shipped includes the plan loader and allocation
guard. For the plan-only baseline, reverse the allocation-guard patch in
backends/rwkvcpp_ref, then build in a separate output directory. Both
applied patches are in research-patches. Compiler and operating-system
differences can produce different library hashes; record your own before
running a comparison.

Use python verify_runtime_source.py to check the extracted source bytes
against SOURCE-IDENTITY.json. This check requires no native build or models.
"""
VERIFY = """from pathlib import Path
import hashlib
import json

root = Path(__file__).resolve().parent
record = json.loads((root / 'SOURCE-IDENTITY.json').read_bytes())
for name, expected in record['files_sha256'].items():
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
        raise SystemExit(f'Missing or changed source: {name}')
print(f"Verified {len(record['files_sha256'])} runtime source files.")
"""


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args])


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def archived(root, commit, paths):
    raw = git(root, 'archive', '--format=zip', commit, '--', *paths)
    with zipfile.ZipFile(io.BytesIO(raw)) as source:
        return {name: source.read(name) for name in source.namelist()
                if not name.endswith('/') and Path(name).suffix.lower() not in BINARIES}


def patch_native(members):
    with tempfile.TemporaryDirectory(prefix='rwkv-native-source-') as tmp:
        path = Path(tmp)
        for name in ('rwkv.cpp', 'rwkv_file_format.inc', 'rwkv_model_loading.inc'):
            (path / name).write_bytes(members[(NATIVE / name).as_posix()])
        for patch in (PLAN_PATCH, GUARD_PATCH):
            subprocess.run(['git', 'apply', '--check', str(patch)], cwd=path, check=True)
            subprocess.run(['git', 'apply', str(patch)], cwd=path, check=True)
        for file in path.iterdir():
            member = NATIVE / file.name
            payload = file.read_bytes()
            reference = (ROOT / member).read_bytes()
            if payload.replace(b'\r\n', b'\n') != reference.replace(b'\r\n', b'\n'):
                raise ValueError(f'Current native source differs from patched revision: {member}')
            members[member.as_posix()] = reference
    for patch in (PLAN_PATCH, GUARD_PATCH):
        members['research-patches/' + patch.name] = patch.read_bytes()


def build(output, overlay):
    with zipfile.ZipFile(overlay) as bundle:
        origin = json.loads(bundle.read('source-identity.json'))
        source = archived(ROOT, origin['base_commit'], ENGINE_PATHS)
        # Keep the documented runtime options with the source implementing them.
        for name, digest in origin['file_sha256'].items():
            if not name.startswith(('overlay/rwkv_ssd/', 'overlay/app/', 'overlay/docs/')):
                continue
            data = bundle.read(name)
            if hash_bytes(data) != digest:
                raise ValueError(f'Modified research overlay: {name}')
            source[name.removeprefix('overlay/')] = data
    native_commit = origin['submodule_heads'][NATIVE.as_posix()]
    ggml_commit = origin['submodule_heads'][GGML.as_posix()]
    if git(ROOT, 'rev-parse', f"{origin['base_commit']}:{NATIVE.as_posix()}").decode().strip() != native_commit:
        raise ValueError('The overlay native revision is not the Git link for the engine')
    if git(ROOT / NATIVE, 'rev-parse', f'{native_commit}:ggml').decode().strip() != ggml_commit:
        raise ValueError('The overlay ggml revision is not the Git link for the native source')
    for root, commit, paths in ((NATIVE, native_commit, NATIVE_PATHS), (GGML, ggml_commit, GGML_PATHS)):
        source.update({(root / name).as_posix(): data
                       for name, data in archived(ROOT / root, commit, paths).items()})
    patch_native(source)
    source['START_HERE.md'] = README.encode()
    source['verify_runtime_source.py'] = VERIFY.encode()
    record = {
        'base_engine': origin['base_commit'], 'native': native_commit, 'ggml': ggml_commit,
        'research_protocol_sha256': origin['study_protocol_sha256'],
        'source_overlay_sha256': hash_bytes(overlay.read_bytes()),
        'files_sha256': {name: hash_bytes(data) for name, data in sorted(source.items())},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'x', zipfile.ZIP_DEFLATED) as result:
        for name, data in sorted(source.items()):
            result.writestr(name, data)
        result.writestr('SOURCE-IDENTITY.json', json.dumps(record, indent=2) + '\n')
    with zipfile.ZipFile(output) as result:
        for name, digest in record['files_sha256'].items():
            if hash_bytes(result.read(name)) != digest:
                raise ValueError(f'Archive verification failed: {name}')
    print(f'{output}: {len(source)} files')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--overlay', type=Path, required=True)
    args = parser.parse_args()
    build(args.out, args.overlay)
