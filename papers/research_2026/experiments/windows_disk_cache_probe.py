"""Measure whether reopening the engine's pack spans bypasses Windows file cache."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import ctypes as ct
from ctypes import wintypes as w
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'papers/research_2026/evidence/2026-11-25-disk-cache-probe'
PACK = ROOT / 'test_model/runtime_pack_2.9b_grouped_quality'
ORDER = (('mmap', 'reopen', 'direct', 'pread'), ('direct', 'pread', 'mmap', 'reopen'),
         ('reopen', 'direct', 'pread', 'mmap'))
SPAN = 4 * 1024 * 1024
ALIGN = 4096  # A common multiple of 512- and 4096-byte logical sectors.


def bind(dll, name, args, result):
    fn = getattr(dll, name)
    fn.argtypes, fn.restype = args, result
    return fn


class RawPDH(ct.Structure):
    _fields_ = [('status', w.DWORD), ('timestamp', w.FILETIME), ('first', ct.c_int64),
                ('second', ct.c_int64), ('multiple', w.DWORD)]


class PhysicalReads:
    def __init__(self, instance):
        pdh = ct.WinDLL('pdh')
        self.query = w.HANDLE()
        self.collect = bind(pdh, 'PdhCollectQueryData', (w.HANDLE,), w.LONG)
        self.value = bind(pdh, 'PdhGetRawCounterValue', (w.HANDLE, ct.POINTER(w.DWORD), ct.POINTER(RawPDH)), w.LONG)
        self.close_query = bind(pdh, 'PdhCloseQuery', (w.HANDLE,), w.LONG)
        open_query = bind(pdh, 'PdhOpenQueryW', (w.LPCWSTR, ct.c_size_t, ct.POINTER(w.HANDLE)), w.LONG)
        add = bind(pdh, 'PdhAddEnglishCounterW', (w.HANDLE, w.LPCWSTR, ct.c_size_t, ct.POINTER(w.HANDLE)), w.LONG)
        self.check(open_query(None, 0, ct.byref(self.query)))
        self.counters = {}
        try:
            for name in ('Disk Read Bytes/sec', 'Disk Reads/sec'):
                handle = w.HANDLE()
                self.check(add(self.query, fr'\PhysicalDisk({instance})\{name}', 0, ct.byref(handle)))
                self.counters[name] = handle
        except BaseException:
            self.close()
            raise

    @staticmethod
    def check(status):
        if status:
            raise OSError(f'PDH status 0x{status & 0xFFFFFFFF:08x}')

    def read(self):
        self.check(self.collect(self.query))
        values = {}
        for name, handle in self.counters.items():
            raw, kind = RawPDH(), w.DWORD()
            self.check(self.value(handle, ct.byref(kind), ct.byref(raw)))
            if raw.status not in {0, 1}:
                raise OSError(f'invalid counter {name}: {raw.status}')
            values[name] = raw.first
        return values

    def close(self):
        self.close_query(self.query)


class UnbufferedFile:
    """Read-only positive control, using the Windows unbuffered file flag."""
    def __init__(self, path):
        dll = ct.WinDLL('kernel32', use_last_error=True)
        create = bind(dll, 'CreateFileW', (w.LPCWSTR, w.DWORD, w.DWORD, ct.c_void_p,
                       w.DWORD, w.DWORD, w.HANDLE), w.HANDLE)
        self.seek = bind(dll, 'SetFilePointerEx', (w.HANDLE, ct.c_int64, ct.c_void_p, w.DWORD), w.BOOL)
        self.read = bind(dll, 'ReadFile', (w.HANDLE, ct.c_void_p, w.DWORD, ct.POINTER(w.DWORD), ct.c_void_p), w.BOOL)
        self.close_file = bind(dll, 'CloseHandle', (w.HANDLE,), w.BOOL)
        self.file = create(str(path), 0x80000000, 7, None, 3, 0x20000000, None)
        if self.file == ct.c_void_p(-1).value:
            raise ct.WinError(ct.get_last_error())
        self.backing = ct.create_string_buffer(SPAN + ALIGN)
        base = ct.addressof(self.backing)
        self.aligned = (base + ALIGN - 1) // ALIGN * ALIGN

    def read_memoryview_span(self, offset, length):
        if length != SPAN or offset % ALIGN:
            raise ValueError('unaligned direct read in fixed trace')
        if not self.seek(self.file, offset, None, 0):
            raise ct.WinError(ct.get_last_error())
        size = w.DWORD()
        if not self.read(self.file, self.aligned, length, ct.byref(size), None):
            raise ct.WinError(ct.get_last_error())
        if size.value != length:
            raise IOError(f'expected {length} direct bytes, read {size.value}')
        # Consume before the next call overwrites this scratch buffer.
        return memoryview((ct.c_char * length).from_address(self.aligned)).cast('B')

    def close(self):
        self.close_file(self.file)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(out, name, record):
    with (out / name).open('x', encoding='utf8') as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write('\n')


def prepare(out, instance):
    from rwkv_ssd.runtime.manifest import Manifest

    out.mkdir(parents=True, exist_ok=True)
    manifest = Manifest.load(PACK)
    offsets = []
    for layer, entries in sorted(manifest.by_layer().items()):
        if not 0 <= layer < 32:
            continue
        for tensor in sorted(entries, key=lambda e: (-e.length, e.name)):
            offset = (tensor.offset + ALIGN - 1) // ALIGN * ALIGN
            if tensor.name.startswith(f'blocks.{layer}.') and offset + SPAN <= tensor.offset + tensor.length:
                offsets.append((tensor.name, offset, SPAN))
                break
    if len(offsets) != 32 or len({x[1] for x in offsets}) != 32:
        raise ValueError(f'expected 32 distinct block spans; found {len(offsets)}')
    sources = [Path(__file__), PACK / 'manifest.json', PACK / 'weights.bin',
               *(ROOT / 'rwkv_ssd/runtime' / f'io_{name}.py' for name in ('mmap', 'pread', 'cold', 'read'))]
    write(out, 'protocol.json', {'counter_instance': instance, 'spans': offsets, 'order': ORDER,
          'hashes': {p.relative_to(ROOT).as_posix(): digest(p) for p in sources},
          'method': 'Explicitly warm the same 32 pack spans before each condition. Compare mmap, held descriptor, reopen per span, and read-only FILE_FLAG_NO_BUFFERING. Hash outputs and collect cumulative physical-disk read bytes before and after each replay. Idle windows precede each cohort.',
          'scope': 'Pack span replay, not generation. Device counters include all activity on this device and cannot assign individual reads to the engine. The direct control bypasses the Windows file cache, not the SSD controller cache.'})


def run(out):
    from rwkv_ssd.runtime.weight_store import open_weight_store

    protocol = json.loads((out / 'protocol.json').read_bytes())
    for name, expected in protocol['hashes'].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f'changed input: {name}')
    path = PACK / 'weights.bin'
    counters = PhysicalReads(protocol['counter_instance'])
    reference = None

    def timed(callback):
        before = counters.read()
        start = time.perf_counter()
        fingerprint = callback()
        elapsed = time.perf_counter() - start
        after = counters.read()
        return {'seconds': elapsed, 'raw_before': before, 'raw_after': after, 'sha256': fingerprint,
                'disk_read_bytes': after['Disk Read Bytes/sec'] - before['Disk Read Bytes/sec'],
                'disk_read_ops': after['Disk Reads/sec'] - before['Disk Reads/sec']}

    try:
        for rep, order in enumerate(protocol['order']):
            write(out, f'{rep}-idle.json', timed(lambda: time.sleep(1)))
            for mode in order:
                with path.open('rb') as warm:
                    buf = bytearray(SPAN)
                    for _name, offset, size in protocol['spans']:
                        warm.seek(offset)
                        if warm.readinto(buf) != size:
                            raise IOError('pack span could not be warmed')
                store = UnbufferedFile(path) if mode == 'direct' else open_weight_store(path, 'cold' if mode == 'reopen' else mode)
                with ExitStack() as cleanup:
                    cleanup.callback(store.close)

                    def replay():
                        h = hashlib.sha256()
                        for _name, offset, size in protocol['spans']:
                            with store.read_memoryview_span(offset, size) as raw:
                                h.update(raw)
                        return h.hexdigest()

                    result = timed(replay)
                if reference is None:
                    reference = result['sha256']
                result['matches_reference'] = result['sha256'] == reference
                write(out, f'{rep}-{mode}.json', result)
                if not result['matches_reference']:
                    raise ValueError(f'wrong bytes for {mode}')
                print(rep, mode, result['disk_read_bytes'], result['disk_read_ops'], flush=True)
    finally:
        counters.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run'))
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--instance', default='0 C:')
    args = parser.parse_args()
    (prepare(args.out, args.instance) if args.action == 'prepare' else run(args.out))
