"""Rebuild and check the HTTP study's BF16 payload from the public checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / 'papers/research_2026'
CHECKPOINT = Path('test_model/rwkv7-g1d-0.1b-20260129-ctx8192.pth')
PACKER = Path('rwkv_ssd/tools/pack_runtime.py')
WEIGHTS = Path('test_model/runtime_pack/weights.bin')
MANIFEST = Path('test_model/runtime_pack/manifest.json')
REFERENCE = PAPER / 'evidence/2026-11-25-http-queue-control/protocol.json'
OPTIONS = ['--model-family', 'rwkv7', '--pack-codec', 'none',
           '--pack-layout', 'default', '--trinity-codebook', 'groupwise_kmeans_residual',
           '--trinity-group-size', '128', '--trinity-quality-preset', 'native_safe', '--scale-group-size', '64']


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, rec):
    with path.open('x', encoding='utf-8') as f:
        json.dump(rec, f, indent=2, allow_nan=False)
        f.write('\n')


def main(out, built):
    out.mkdir(parents=True, exist_ok=False)
    built = built.resolve()
    if built.exists():
        raise FileExistsError(built)
    recorded = json.loads(REFERENCE.read_bytes())['identity']
    expected_ckpt = recorded[CHECKPOINT.as_posix()]
    expected_payload = recorded[WEIGHTS.as_posix()]
    actual_ckpt = sha(ROOT / CHECKPOINT)
    command = [sys.executable, '-m', 'rwkv_ssd.tools.pack_runtime', '--input', str(CHECKPOINT),
               '--output', str(built), *OPTIONS]
    write(out / 'protocol.json', dict(question='Can the measured BF16 payload be regenerated from the public checkpoint?',
          runner_sha256=sha(Path(__file__)), packer_sha256=sha(ROOT / PACKER), reference_sha256=sha(REFERENCE),
          actual_checkpoint_sha256=actual_ckpt, expected_checkpoint_sha256=expected_ckpt,
          expected_payload_sha256=expected_payload, args=command[1:]))
    if actual_ckpt != expected_ckpt:
        raise ValueError('wrong source checkpoint')
    logfile = out / 'packer.log'
    with logfile.open('xb') as log:
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=180)
    report = dict(returncode=result.returncode, log_sha256=sha(logfile))
    if result.returncode == 0:
        payload = built / 'weights.bin'
        report.update(created_bytes=payload.stat().st_size, created_sha256=sha(payload),
                      recreated_manifest_sha256=sha(built / 'manifest.json'),
                      historical_manifest_sha256=recorded[MANIFEST.as_posix()])
        report['matched_payload'] = report['created_sha256'] == expected_payload
        if (ROOT / MANIFEST).exists() and sha(ROOT / MANIFEST) == recorded[MANIFEST.as_posix()]:
            original = json.loads((ROOT / MANIFEST).read_bytes())
            recreated = json.loads((built / 'manifest.json').read_bytes())
            report['exact_tensor_entries'] = original['tensors'] == recreated['tensors']
    write(out / 'result.json', report)
    print(json.dumps(report, indent=2))
    if not report.get('matched_payload'):
        raise RuntimeError('a fresh build did not reproduce the weight payload')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pack-output', type=Path, required=True)
    args = parser.parse_args()
    main(args.out, args.pack_output)
