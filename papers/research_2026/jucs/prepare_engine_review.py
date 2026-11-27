"""Package the engine article, evidence and a model-free commit audit."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[3]
PAPER = Path('papers/research_2026')
STUDIES = (
    '2026-11-12-practical', '2026-11-12-shared-parity', '2026-11-24-packed-norm',
    '2026-11-24-matched-budget', '2026-11-24-calibrated-allocation',
    '2026-11-25-http-workers', '2026-11-25-shared-scaling',
    '2026-11-25-shared-scaling-001b', '2026-11-25-shared-scaling-rwkv7a',
    '2026-11-25-native-plan', '2026-11-25-native-plan-small', '2026-11-25-native-commit-budget',
    '2026-11-25-native-commit-replay',
)
RUNNERS = ('analyze_native_commit_budget', 'native_commit_budget',
           'native_commit_replay', 'practical_deployment', 'native_plan_parity',
           'native_plan_absent_checkpoint', 'native_plan_small', 'http_worker_scaling',
           'shared_session_parity', 'shared_scaling', 'shared_scaling_rwkv7a',
           'audit_deployment_metadata')
DEPLOYMENT_PLANS = (
    '2026-11-25-native-plan/rwkv7-g1g-2.9b.plan',
    '2026-11-25-native-plan-small/rwkv7-g1d-0.1b.plan',
)
FOLLOWUP_STUDIES = ('2026-11-25-http-shared-trace', '2026-11-25-disk-cache-probe',
                    '2026-11-25-http-shared-trace-v2')
FOLLOWUP_RUNNERS = ('http_shared_trace', 'review_http_shared_trace', 'windows_disk_cache_probe')
CONTROL_AUDITS = {
    '2026-11-25-http-queue-control': 'review_http_queue_control',
    '2026-11-25-generation-io-v2': 'review_windows_generation_io',
    '2026-11-25-native-row-embedding': 'review_native_row_embedding',
}
CONTROL_RUNNERS = ('http_queue_control', 'windows_generation_io', 'windows_generation_io_v2', 'windows_aligned_pack',
                   'check_windows_aligned_pack', 'reproduce_http_pack', 'native_row_embedding', *CONTROL_AUDITS.values())
CONTEXT_STUDY = '2026-11-25-native-embedding-context'
CONTEXT_AUDIT = 'review_native_embedding_context'
REBUILD_STUDY = '2026-11-25-native-plan-pack-rebuild'
REBUILD_AUDIT = 'review_native_plan_pack_rebuild'
PORTABILITY_STUDY = '2026-11-25-native-plan-fedora-wsl-v2'
PORTABILITY_AUDIT = 'review_native_plan_portability'
PORTABILITY_MAGNITUDE = '2026-11-25-native-portability-magnitude'
PREFIX_TWO_PASS = '2026-11-25-native-prefix-cache-candidate'
PREFIX_ONE_SWEEP = '2026-11-25-native-prefix-single-sweep'
PREFIX_RUNNERS = ('native_prefix_replay', 'review_prefix_tokenization',
                  'review_native_prefix_replay', 'review_native_prefix_sweep')
PREFIX_TOKENIZER_INPUTS = (
    'backends/rwkvcpp_ref/python/rwkv_cpp/rwkv_world_tokenizer.py',
    'backends/rwkvcpp_ref/python/rwkv_cpp/rwkv_vocab_v20230424.txt',
    'rwkv_ssd/runtime/token_prefix.py',
)
PREFIX_TIMING = '2026-11-25-native-prefix-timing'
README = """# SSD-RWKV engine article review bundle

Start with `papers/research_2026/jucs/engine_systems.pdf`. This archive holds
the reading copy, extended report, selected evidence, and experiment code.
See `papers/research_2026/jucs/REVIEWER_START.md` for a short native replay.
For a model-free, standard-library integrity and commit-result audit:

    python papers/research_2026/jucs/prepare_engine_review.py verify

The audit verifies both native plans against the frozen protocols and checks
the 2.9B plan's manifest and certificate binding without weights. It
recomputes the 12 baseline and five replay rows from the raw records.
It audits the recorded HTTP traces and their per-batch bytes and
Job counters, the native generation storage counters, and the prefix
cache comparisons if included. Other studies preserve their procedures. This is
a recorded-data package; model weights, native binaries and the complete
engine checkout are separate prerequisites for a native run. See the
reproduction guide and frozen input hashes. The J.UCS style is obtained
from the publisher. This local review package retains unredacted diagnostic
logs and has no public identifier. Review the included paths and metadata
before public deposit. See the license files for scope.
"""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify(root):
    digests = json.loads((root / 'SHA256.json').read_text(encoding='utf8'))
    for name, digest in digests.items():
        if sha((root / name).read_bytes()) != digest:
            raise ValueError(f'Changed archive member: {name}')
    evidence = root / PAPER / 'evidence'
    experiment = root / PAPER / 'experiments'
    plan_files = {(PAPER / 'evidence' / name).as_posix() for name in DEPLOYMENT_PLANS}
    if {p for p in digests if Path(p).suffix == '.plan'} != plan_files:
        raise ValueError('Expected exactly the two frozen native plans')
    large = evidence / DEPLOYMENT_PLANS[0]
    subprocess.run([sys.executable, str(experiment / 'audit_deployment_metadata.py'),
                    '--evidence', str(large.parent), '--metadata', str(large.parent / 'pack_metadata')],
                   cwd=root, stdout=subprocess.DEVNULL, check=True)
    small = evidence / DEPLOYMENT_PLANS[1]
    small_protocol = json.loads((small.parent / 'protocol.json').read_bytes())
    small_data = small.read_bytes()
    if (len(small_data) != small_protocol['plan_metadata']['plan_bytes']
            or sha(small_data) != small_protocol['identity'][small.relative_to(root).as_posix()]):
        raise ValueError('0.1B plan differs from its frozen protocol')
    print('Both native plans and the 2.9B pack metadata bindings verified.')
    rebuild = evidence / '2026-11-25-http-pack-rebuild'
    if rebuild.is_dir():
        protocol = json.loads((rebuild / 'protocol.json').read_bytes())
        record = json.loads((rebuild / 'result.json').read_bytes())
        original = evidence / '2026-11-25-http-queue-control/protocol.json'
        expected = json.loads(original.read_bytes())['identity']['test_model/runtime_pack/weights.bin']
        if (protocol['reference_sha256'] != sha(original.read_bytes())
                or record['log_sha256'] != sha((rebuild / 'packer.log').read_bytes())
                or record['returncode'] != 0 or not record['matched_payload']
                or not record['exact_tensor_entries']
                or record['created_sha256'] != protocol['expected_payload_sha256'] or record['created_sha256'] != expected):
            raise ValueError('BF16 pack rebuild record does not match the recorded HTTP input')
    with tempfile.TemporaryDirectory(prefix='rwkv-review-') as work:
        for phase, script, args in (
            ('budget', 'analyze_native_commit_budget', ['--folder']),
            ('replay', 'native_commit_replay', ['summarize', '--out']),
        ):
            original = evidence / f'2026-11-25-native-commit-{phase}'
            copy = Path(work) / phase
            copy.mkdir()
            for file in original.iterdir():
                if file.is_file() and file.name != 'analysis.json':
                    (copy / file.name).write_bytes(file.read_bytes())
            subprocess.run([sys.executable, str(experiment / f'{script}.py'), *args, str(copy)],
                           cwd=root, stdout=subprocess.DEVNULL, check=True)
            calculated = json.loads((copy / 'analysis.json').read_text(encoding='utf8'))
            recorded = json.loads((original / 'analysis.json').read_text(encoding='utf8'))
            if calculated != recorded:
                raise ValueError(f'Recomputed analysis differs: {phase}')
        for name, script in {'2026-11-25-http-shared-trace-v2': 'review_http_shared_trace',
                             **CONTROL_AUDITS, CONTEXT_STUDY: CONTEXT_AUDIT,
                             REBUILD_STUDY: REBUILD_AUDIT, PORTABILITY_STUDY: PORTABILITY_AUDIT}.items():
            study = evidence / name
            if study.is_dir():
                replay = Path(work) / f'{script}.json'
                subprocess.run([sys.executable, str(experiment / f'{script}.py'),
                                '--folder', str(study), '--output', str(replay)],
                               stdout=subprocess.DEVNULL, check=True)
                if json.loads(replay.read_bytes()) != json.loads((study / 'review-audit.json').read_bytes()):
                    raise ValueError(f'Recomputed audit differs: {name}')
                print(f'{name}: raw outcomes verified.')
        one_sweep = evidence / PREFIX_ONE_SWEEP
        if one_sweep.is_dir():
            two_pass = evidence / PREFIX_TWO_PASS
            token_probe = Path(work) / 'prefix-tokenization'
            token_probe.mkdir()
            frozen = 'tokenization-protocol.json'
            (token_probe / frozen).write_bytes((two_pass / frozen).read_bytes())
            subprocess.run([sys.executable, str(experiment / 'review_prefix_tokenization.py'),
                            'run', '--out', str(token_probe)], stdout=subprocess.DEVNULL, check=True)
            result = 'tokenization-result.json'
            if json.loads((token_probe / result).read_bytes()) != json.loads((two_pass / result).read_bytes()):
                raise ValueError('Recomputed World tokenizer boundary probe differs')
            replay = Path(work) / 'prefix-sweep.json'
            subprocess.run([sys.executable, str(experiment / 'review_native_prefix_sweep.py'),
                            '--two-pass', str(two_pass), '--one-sweep', str(one_sweep),
                            '--output', str(replay)], stdout=subprocess.DEVNULL, check=True)
            if json.loads(replay.read_bytes()) != json.loads((one_sweep / 'review-audit.json').read_bytes()):
                raise ValueError('Recomputed prefix sweep audit differs')
            print('Both native prefix candidates and cold provider contrasts verified.')
        timing = evidence / PREFIX_TIMING
        if timing.is_dir():
            for model in ('small', 'large'):
                replay = Path(work) / f'prefix-timing-{model}.json'
                subprocess.run([sys.executable, str(experiment / 'review_native_prefix_timing.py'),
                                '--folder', str(timing / model), '--output', str(replay)],
                               stdout=subprocess.DEVNULL, check=True)
                if json.loads(replay.read_bytes()) != json.loads((timing / model / 'review-audit.json').read_bytes()):
                    raise ValueError(f'Recomputed prefix timing audit differs: {model}')
            print('Counterbalanced native prefix timing records verified.')
        magnitude = evidence / PORTABILITY_MAGNITUDE
        if magnitude.is_dir():
            protocol = (magnitude / 'protocol.json').read_bytes()
            expected = json.loads(protocol)['historic_signatures']
            audit = json.loads((magnitude / 'review-audit.json').read_bytes())
            if audit['protocol_sha256'] != sha(protocol) or not audit['all_historical_signatures_exact']:
                raise ValueError('Portability magnitude audit is incomplete')
            for system, references in expected.items():
                raw = (magnitude / system / 'raw.jsonl').read_bytes()
                run = json.loads((magnitude / system / 'run.json').read_bytes())
                if run['raw_sha256'] != sha(raw) or run['protocol_sha256'] != sha(protocol):
                    raise ValueError(f'Invalid portability provenance: {system}')
                for i, (line, reference) in enumerate(zip(raw.splitlines(), references, strict=True)):
                    row = json.loads(line)
                    if (row['index'] != i or not row['streaming']
                            or any(row[k] != v for k, v in reference.items())):
                        raise ValueError(f'Historical portability signature differs: {system}/{i}')
                    for kind in ('logits', 'state'):
                        arr = (magnitude / system / f'{i}-{kind}.f32').read_bytes()
                        if sha(arr) != row[kind + '_sha256']:
                            raise ValueError(f'Portability array digest differs: {system}/{i}/{kind}')
            print('Portability arrays match the frozen historical output signatures.')
    print('Archive hashes and all 17 raw memory-cap outcomes verified.')


def build(output, *, followup=False, controls=False, prefill_context=False, native_rebuild=False,
          portability=False, prefix=False, prefix_timing=False, portability_magnitude=False):
    prefix = prefix or prefix_timing
    portability = portability or portability_magnitude
    native_rebuild = native_rebuild or portability
    prefill_context = prefill_context or native_rebuild
    controls = controls or prefill_context
    followup = followup or controls
    members = {
        Path('LICENSE'), Path('NOTICE'), Path('backends/rwkvcpp_ref/LICENSE'), Path(__file__).relative_to(ROOT),
        *(PAPER / name for name in ('LICENSE-manuscripts.txt', 'LICENSE-evidence.txt',
                                    'REPRODUCE.md', 'PRACTICAL_CLAIMS.md', 'ENGINE_PUBLICATION.md',
                                    'main_technical_report.pdf', 'main_technical_report.tex',
                                    'sources/main_technical_report.md', 'generate_preprints.py',
                                    'jucs/README.md', 'jucs/REVIEWER_START.md', 'jucs/reviewer_native_plan.py',
                                    'jucs/prepare_engine_review.py',
                                    'jucs/build_article.py', 'jucs/engine_article.md', 'jucs/engine_cover_letter.md',
                                    'jucs/engine_systems.tex', 'jucs/engine_systems.pdf')),
        *(PAPER / 'experiments' / f'{name}.py' for name in RUNNERS),
    }
    if followup:
        members.update(PAPER / 'experiments' / f'{name}.py' for name in FOLLOWUP_RUNNERS)
        members.add(PAPER / 'jucs/prepare_source_overlay.py')
        if not (ROOT / PAPER / 'evidence' / FOLLOWUP_STUDIES[-1] / 'review-audit.json').is_file():
            raise FileNotFoundError('Complete the same-endpoint trace audit before packaging it')
    if controls:
        members.update(PAPER / 'experiments' / f'{name}.py' for name in CONTROL_RUNNERS)
        for name in CONTROL_AUDITS:
            if not (ROOT / PAPER / 'evidence' / name / 'review-audit.json').is_file():
                raise FileNotFoundError(f'Complete {name} audit before packaging it')
    if prefill_context:
        members.update(PAPER / 'experiments' / f'{name}.py'
                       for name in ('native_embedding_context', CONTEXT_AUDIT))
        members.add(PAPER / 'jucs/prepare_runtime_source.py')
        if not (ROOT / PAPER / 'evidence' / CONTEXT_STUDY / 'review-audit.json').is_file():
            raise FileNotFoundError('Complete the context study audit before packaging it')
    if native_rebuild:
        members.update(PAPER / 'experiments' / f'{name}.py'
                       for name in ('reproduce_native_plan_pack', REBUILD_AUDIT))
        if not (ROOT / PAPER / 'evidence' / REBUILD_STUDY / 'review-audit.json').is_file():
            raise FileNotFoundError('Complete the 2.9B rebuild audit before packaging it')
    if portability:
        members.update(PAPER / 'experiments' / f'{name}.py'
                       for name in ('native_plan_portability', PORTABILITY_AUDIT))
        members.add(PAPER / 'experiments/native_plan_wsl.sh')
        if not (ROOT / PAPER / 'evidence' / PORTABILITY_STUDY / 'review-audit.json').is_file():
            raise FileNotFoundError('Complete the Fedora replay audit before packaging it')
        members.update(PAPER / 'evidence' / study / filename for study, filename in (
            (PORTABILITY_STUDY, 'exit-status.txt'), (PORTABILITY_STUDY, 'python-dependencies.txt'),
            ('2026-11-25-native-plan-fedora-wsl', 'exit-status.txt')))
    if prefix:
        if not (ROOT / PAPER / 'evidence' / PREFIX_ONE_SWEEP / 'review-audit.json').is_file():
            raise FileNotFoundError('Complete the two-model prefix sweep audit before packaging it')
        members.update(PAPER / 'experiments' / f'{name}.py' for name in PREFIX_RUNNERS)
        members.update(map(Path, PREFIX_TOKENIZER_INPUTS))
    if prefix_timing:
        for model in ('small', 'large'):
            if not (ROOT / PAPER / 'evidence' / PREFIX_TIMING / model / 'review-audit.json').is_file():
                raise FileNotFoundError(f'Complete the {model} prefix timing audit before packaging it')
        members.update(PAPER / 'experiments' / f'{name}.py'
                       for name in ('native_prefix_timing', 'review_native_prefix_timing'))
        members.add(PAPER / 'evidence' / PREFIX_TIMING / 'README.md')
    if portability_magnitude:
        study = ROOT / PAPER / 'evidence' / PORTABILITY_MAGNITUDE
        if not (study / 'review-audit.json').is_file():
            raise FileNotFoundError('Complete the numerical portability audit before packaging it')
        members.add(PAPER / 'experiments/native_portability_magnitude.py')
        members.update(p.relative_to(ROOT) for p in study.rglob('*.f32'))
    control_studies = ('2026-11-25-generation-io', *CONTROL_AUDITS, '2026-11-25-http-pack-rebuild')
    for name in (STUDIES + (FOLLOWUP_STUDIES if followup else ()) + (control_studies if controls else ())
                 + ((CONTEXT_STUDY, '2026-11-25-runtime-source-access') if prefill_context else ())
                 + ((REBUILD_STUDY,) if native_rebuild else ())
                 + ((PORTABILITY_STUDY, '2026-11-25-native-plan-fedora-wsl') if portability else ())
                 + ((PREFIX_TWO_PASS, PREFIX_ONE_SWEEP) if prefix else ())
                 + ((PREFIX_TIMING,) if prefix_timing else ())
                 + ((PORTABILITY_MAGNITUDE,) if portability_magnitude else ())):
        study = ROOT / PAPER / 'evidence' / name
        if not study.is_dir():
            raise FileNotFoundError(study)
        members.update(p.relative_to(ROOT) for p in study.rglob('*')
                       if p.is_file() and p.suffix in {'.md', '.json', '.log', '.patch', '.jsonl'})
    members.update(p.relative_to(ROOT) for p in (ROOT / PAPER / 'figures').glob('*.pdf'))
    members.update(PAPER / 'evidence' / name for name in DEPLOYMENT_PLANS)
    digests = {'START_HERE.md': sha(README.encode())}
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('START_HERE.md', README)
        for file in sorted(members):
            data = (ROOT / file).read_bytes()
            digests[file.as_posix()] = sha(data)
            archive.writestr(file.as_posix(), data)
        archive.writestr('SHA256.json', json.dumps(digests, indent=2) + '\n')
    with tempfile.TemporaryDirectory(prefix='rwkv-package-') as work:
        with zipfile.ZipFile(output) as archive:
            archive.extractall(work)
        verify(Path(work))
    print(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('build', 'verify'))
    parser.add_argument('--out', type=Path, default=ROOT / PAPER / 'release/2026-11-25-engine/engine-review.zip')
    parser.add_argument('--followup', action='store_true')
    parser.add_argument('--controls', action='store_true')
    parser.add_argument('--prefill-context', action='store_true')
    parser.add_argument('--native-rebuild', action='store_true')
    parser.add_argument('--portability', action='store_true')
    parser.add_argument('--prefix', action='store_true')
    parser.add_argument('--prefix-timing', action='store_true')
    parser.add_argument('--portability-magnitude', action='store_true')
    opts = parser.parse_args()
    if opts.action == 'build':
        build(opts.out, followup=opts.followup, controls=opts.controls,
              prefill_context=opts.prefill_context, native_rebuild=opts.native_rebuild,
              portability=opts.portability, prefix=opts.prefix, prefix_timing=opts.prefix_timing,
              portability_magnitude=opts.portability_magnitude)
    else:
        verify(ROOT)
