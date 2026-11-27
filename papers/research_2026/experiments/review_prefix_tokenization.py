"""Verify whether native RWKV tokenization permits reuse at a text boundary."""
from __future__ import annotations

import argparse
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
NATIVE = ROOT / 'backends/rwkvcpp_ref/python/rwkv_cpp'
TOKENIZER = NATIVE / 'rwkv_world_tokenizer.py'
VOCAB = NATIVE / 'rwkv_vocab_v20230424.txt'
HELPER = ROOT / 'rwkv_ssd/runtime/token_prefix.py'
CASES = (
    ('merge_no_common_prefix', 'hel', 'lo, world!'),
    ('merge_trailing_space', 'Hello ', 'world!'),
    ('merge_newlines', 'Context:\n', '\nExplain the result.'),
    ('preserved_prefix', 'You are a careful assistant.\n\n', 'User: Summarize the result.'),
    ('merge_normal_instruction', 'Answers must be concise. ', 'Explain the result.'),
    ('empty_suffix', 'Instruction: summarize.', ''),
    ('one_token', 'a', ''),
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(path):
    spec = spec_from_file_location(path.stem, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write(path, result):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    write(out / 'tokenization-protocol.json', {
        'scope': 'Hand-picked structural cases using the real bundled World tokenizer. '
                 'This is a regression probe, not an estimate of how often token boundaries merge.',
        'identity': {path.relative_to(ROOT).as_posix(): digest(path)
                     for path in (TOKENIZER, VOCAB, HELPER, Path(__file__))},
        'cases': CASES,
    })


def run(out):
    record = json.loads((out / 'tokenization-protocol.json').read_bytes())
    for name, digest_wanted in record['identity'].items():
        if digest(ROOT / name) != digest_wanted:
            raise ValueError(f'frozen input changed: {name}')
    tokenizer = load_module(TOKENIZER).WorldTokenizer(VOCAB)
    helper = load_module(HELPER)
    rows = []
    for label, text_prefix, text_suffix in record['cases']:
        full = tokenizer.encode(text_prefix + text_suffix)
        prefix = tokenizer.encode(text_prefix)
        suffix = tokenizer.encode(text_suffix)
        count = helper.reusable_prefix_length(full, prefix)
        key = helper.token_prefix_key('test-namespace', full[:count]) if count else None
        if prefix[:count] + full[count:] != full or not full[count:]:
            raise ValueError(f'candidate partition changes the prompt or leaves no input: {label}')
        legacy = prefix + (suffix or [0])
        rows.append({'case': label, 'full_ids': full, 'prefix_ids': prefix, 'suffix_ids': suffix,
                     'legacy_ids': legacy, 'legacy_differs': legacy != full,
                     'candidate_cached_ids': prefix[:count], 'candidate_suffix_ids': full[count:],
                     'candidate_key': key})
    write(out / 'tokenization-result.json', {'rows': rows})
    for row in rows:
        print(f"{row['case']}: legacy_differs={row['legacy_differs']} "
              f"safe_prefix={len(row['candidate_cached_ids'])}/{len(row['full_ids'])}")


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('prepare', 'run'))
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    (prepare if args.action == 'prepare' else run)(args.out)
