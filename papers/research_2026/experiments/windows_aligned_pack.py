"""Matched buffered/unbuffered Windows readers for the storage study."""
from __future__ import annotations

import ctypes as ct
from ctypes import wintypes as w
from pathlib import Path
import sys
from threading import Lock

from rwkv_ssd.runtime.weight_store_base import WeightStore
from windows_disk_cache_probe import bind


class StorageInfo(ct.Structure):
    _fields_ = [(field, w.DWORD) for field in (
        'logical', 'atomic', 'performance', 'effective_atomic', 'flags',
        'sector_alignment_offset', 'partition_alignment_offset')]


class AlignedPack(WeightStore):
    """Read immutable packed weights with the same aligned copy path in both arms."""

    def __init__(self, path: Path, *, unbuffered: bool) -> None:
        if sys.platform != 'win32':
            raise OSError('AlignedPack requires Windows')
        dll = ct.WinDLL('kernel32', use_last_error=True)
        create = bind(dll, 'CreateFileW', (w.LPCWSTR, w.DWORD, w.DWORD, ct.c_void_p,
                       w.DWORD, w.DWORD, w.HANDLE), w.HANDLE)
        self._seek = bind(dll, 'SetFilePointerEx', (w.HANDLE, ct.c_int64, ct.c_void_p, w.DWORD), w.BOOL)
        self._read = bind(dll, 'ReadFile', (w.HANDLE, ct.c_void_p, w.DWORD, ct.POINTER(w.DWORD), ct.c_void_p), w.BOOL)
        self._close = bind(dll, 'CloseHandle', (w.HANDLE,), w.BOOL)
        get_size = bind(dll, 'GetFileSizeEx', (w.HANDLE, ct.POINTER(ct.c_int64)), w.BOOL)
        get_info = bind(dll, 'GetFileInformationByHandleEx', (w.HANDLE, ct.c_int, ct.c_void_p, w.DWORD), w.BOOL)
        # Open read-only and deny concurrent writes and removal.
        handle = create(str(path), 0x80000000, 1, None, 3, 0x20000000 if unbuffered else 0x80, None)
        if handle == ct.c_void_p(-1).value:
            raise ct.WinError(ct.get_last_error())
        self._handle = handle
        self._lock = Lock()
        try:
            size, storage = ct.c_int64(), StorageInfo()
            if not get_size(handle, ct.byref(size)) or not get_info(handle, 16, ct.byref(storage), ct.sizeof(storage)):
                raise ct.WinError(ct.get_last_error())
            self.file_bytes = size.value
            self.alignment = max(storage.logical, storage.atomic, storage.performance, storage.effective_atomic)
            if (not storage.logical or self.alignment > 65536 or
                    self.alignment & (self.alignment - 1) or self.alignment % storage.logical):
                raise OSError(f'unsupported storage geometry: {storage.logical}, {self.alignment}')
            self.chunk_bytes = 2 ** 22
            self._scratch = ct.create_string_buffer(self.chunk_bytes + self.alignment - 1)
            self._address = (ct.addressof(self._scratch) + self.alignment - 1) & -self.alignment
            self._counts = [0, 0, 0, 0]
        except BaseException:
            self.close()
            raise

    def _validate(self, offset, length):
        if offset < 0 or length < 0 or offset + length > self.file_bytes:
            raise ValueError(f'out-of-range pack read: [{offset}, {offset + length})')

    def _copy(self, offset, dest):
        self._validate(offset, len(dest))
        with self._lock:
            if self._handle is None:
                raise ValueError('pack is closed')
            if not dest:
                return
            base = ct.addressof(ct.c_char.from_buffer(dest))
            end = offset + len(dest)
            position = offset
            aligned = offset & -self.alignment
            if not self._seek(self._handle, aligned, None, 0):
                raise ct.WinError(ct.get_last_error())
            while position < end:
                want = min(self.chunk_bytes, ((end - aligned + self.alignment - 1) & -self.alignment))
                got = w.DWORD()
                if not self._read(self._handle, self._address, want, ct.byref(got), None):
                    raise ct.WinError(ct.get_last_error())
                limit = min(aligned + want, end)
                if got.value < limit - aligned:
                    raise OSError(f'short read at {aligned}: need {limit - aligned}, got {got.value}')
                ct.memmove(base + position - offset, self._address + position - aligned, limit - position)
                self._counts[0] += 1
                self._counts[1] += want
                self._counts[2] += got.value
                position = limit
                aligned += want
            self._counts[3] += len(dest)

    def counts(self):
        with self._lock:
            return dict(zip(('calls', 'requested_bytes', 'returned_bytes', 'delivered_bytes'), self._counts, strict=True))

    def read_range(self, entry, byte_offset, length, dest):
        if byte_offset < 0 or length < 0 or byte_offset + length > entry.length or dest.nbytes < length:
            raise ValueError(f'invalid read for tensor {entry.name}')
        self._copy(entry.offset + byte_offset, dest.cast('B')[:length])

    def read_bytearray_span(self, offset, length):
        self._validate(offset, length)
        result = bytearray(length)
        self._copy(offset, memoryview(result))
        return result

    def read_bytes_span(self, offset, length):
        return bytes(self.read_bytearray_span(offset, length))

    def read_bytes(self, entry):
        return self.read_bytes_span(entry.offset, entry.length)

    def close(self):
        with self._lock:
            if self._handle is not None:
                self._close(self._handle)
                self._handle = None
