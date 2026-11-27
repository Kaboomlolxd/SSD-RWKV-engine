"""Check the 2.9B deployment metadata and optionally verify a locally rebuilt pack."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct

PAPER = Path(__file__).resolve().parents[1]
EVIDENCE = PAPER / 'evidence/2026-11-25-native-plan'
FROZEN_PACK_METADATA = EVIDENCE / 'pack_metadata'
HEADER = struct.Struct('<6I')
PLAN = 'rwkv7-g1g-2.9b.plan'
PACK_FILES = ('manifest.json', 'meta.json', 'quality_certificate.json')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical_sha(value):
    return sha(json.dumps(value, sort_keys=True, separators=(',', ':'),
                          ensure_ascii=False).encode('utf-8'))


def expect(ok, why):
    if not ok:
        raise ValueError(why)


def audit(evidence, metadata):
    protocol = json.loads((evidence / 'protocol.json').read_bytes())
    manifest, pack_meta, cert = (metadata.joinpath(name).read_bytes() for name in PACK_FILES)
    declared = json.loads(manifest)
    info = json.loads(pack_meta)
    reference = protocol['inputs']
    raw = (evidence / PLAN).read_bytes()
    expect(len(raw) == protocol['plan']['bytes'] and sha(raw) == protocol['plan']['sha256'], 'plan differs')
    expect(len(manifest) == reference['pack_manifest']['bytes']
           and sha(manifest) == reference['pack_manifest']['sha256'], 'manifest differs')
    magic, format_ver, vocab, width, layers, dtype = HEADER.unpack_from(raw)
    offset = HEADER.size
    expect(magic == 0x706B7772 and format_ver in (100, 101) and dtype == 1
           and struct.unpack_from('<I', raw, offset)[0] == protocol['plan']['format_version'], 'bad plan header')
    expect((vocab, width, layers) == (info['vocab_size'], info['n_embd'], info['n_layer']), 'wrong architecture')
    offset += 4
    expect(raw[offset:offset + 32].hex() == sha(manifest)
           and raw[offset + 32:offset + 64].hex() == reference['pack_weights']['sha256'], 'wrong pack binding')
    source_header = HEADER.pack(0x67676D66, format_ver, vocab, width, layers, dtype)
    expect(raw[offset + 64:offset + 96].hex() == sha(source_header + raw[offset + 96:]), 'wrong descriptor digest')
    offset += 96
    names = set()
    while offset < len(raw):
        rank, size, kind = struct.unpack_from('<3I', raw, offset)
        offset += 12
        expect(1 <= rank <= 3 and 0 < size < 64 and kind in (0, 1), 'bad tensor record')
        dims = struct.unpack_from(f'<{rank}I', raw, offset)
        offset += 4 * rank
        expect(all(0 < d <= 1_048_576 for d in dims) and offset + size <= len(raw), 'bad tensor extent')
        name = raw[offset:offset + size].decode('utf-8')
        offset += size
        expect(name not in names, 'duplicate tensor descriptor')
        names.add(name)
    expect(len(names) == protocol['plan']['tensor_records'], 'incorrect descriptor count')
    actual_certs = json.loads(cert)
    meta_decl = declared['meta']
    cert_manifest = {**declared, 'meta': {
        key: value for key, value in meta_decl.items()
        if key not in ('quality_certificate_file', 'quality_certificate_sha256')
    }}
    expect(declared['weights_file'] == 'weights.bin'
           and meta_decl['total_bytes'] == reference['pack_weights']['bytes']
           and meta_decl['weights_sha256'] == reference['pack_weights']['sha256']
           and meta_decl['quality_certificate_file'] == 'quality_certificate.json'
           and meta_decl['quality_certificate_sha256'] == sha(cert)
           and actual_certs['version'] == 2
           and actual_certs['manifest_sha256'] == canonical_sha(cert_manifest)
           and actual_certs['meta_json_sha256'] == canonical_sha(info)
           and actual_certs['artifact_sha256_by_file']['weights.bin'] == reference['pack_weights']['sha256']
           and actual_certs['passed'], 'pack, sidecar and certificate disagree')
    return {
        'plan_bytes': len(raw), 'tensor_descriptors': len(names), 'plan_sha256': sha(raw),
        'manifest_sha256': sha(manifest), 'meta_sha256': sha(pack_meta), 'certificate_sha256': sha(cert),
        'expected_weights_bytes': reference['pack_weights']['bytes'],
        'expected_weights_sha256': reference['pack_weights']['sha256'],
        'weights_present_or_validated': False,
    }


def audit_rebuilt_pack(report, metadata, rebuilt):
    original = json.loads((metadata / 'manifest.json').read_bytes())
    current = json.loads((rebuilt / 'manifest.json').read_bytes())
    expect(original['tensors'] == current['tensors'], 'rebuilt pack tensor entries differ')
    expect(current.get('weights_file') == 'weights.bin' and not current.get('weights_files'),
           'rebuilt pack does not declare one weights.bin payload')
    payload = rebuilt / 'weights.bin'
    expect(payload.stat().st_size == report['expected_weights_bytes'], 'rebuilt weights size differs')
    with payload.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    expect(digest == report['expected_weights_sha256'], 'rebuilt weights checksum differs')
    return {**report, 'weights_present_or_validated': True, 'rebuilt_tensor_entries_match': True}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=EVIDENCE)
    parser.add_argument('--metadata', type=Path, default=FROZEN_PACK_METADATA)
    parser.add_argument('--rebuilt-pack', type=Path, help='verify payload and tensor entries before copying metadata')
    args = parser.parse_args()
    result = audit(args.evidence, args.metadata)
    if args.rebuilt_pack is not None:
        result = audit_rebuilt_pack(result, args.metadata, args.rebuilt_pack)
    print(json.dumps(result, indent=2))
