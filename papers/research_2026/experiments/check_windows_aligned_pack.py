"""Verify matched pack readers across misaligned ranges, chunk boundaries and EOF."""
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from windows_disk_cache_probe import ROOT  # Adds the engine to the import path.
from windows_aligned_pack import AlignedPack


if __name__ == '__main__':
    rng = random.Random(2415)
    size = 2**22 + 9139
    payload = rng.randbytes(size)
    spans = [(0, 0), (0, size), (1, 37), (4095, 16), (size - 99, 99), (size, 0), (size - 1, 1)]
    spans += [(off, rng.randint(0, size-off)) for off in (rng.randrange(size) for _ in range(40))]
    reference = None
    with TemporaryDirectory(dir=ROOT) as directory:
        path = Path(directory) / 'weights.bin'
        path.write_bytes(payload)
        for direct in (False, True):
            with AlignedPack(path, unbuffered=direct) as reader:
                for offset, length in spans:
                    assert reader.read_bytes_span(offset, length) == payload[offset:offset+length]
                entry = SimpleNamespace(name='tail', offset=size-99, length=99)
                result = bytearray(30)
                reader.read_range(entry, 70, 29, memoryview(result))
                assert result == payload[-29:] + b'\0'
                for offset, length in [(-1, 1), (0, -1), (size, 1)]:
                    try:
                        reader.read_bytearray_span(offset, length)
                    except ValueError:
                        pass
                    else:
                        raise AssertionError((direct, offset, length))
                record = (reader.alignment, reader.counts())
                if reference is None:
                    reference = record
                assert record == reference
                print(f'unbuffered={direct}, {len(spans)} spans and one tensor range matched; {record}')
