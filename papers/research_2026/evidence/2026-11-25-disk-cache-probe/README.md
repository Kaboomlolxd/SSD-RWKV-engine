# What reopening a weight file does on Windows

We replayed 32 aligned 4 MiB spans selected from the 2.9B production U8
pack, one per block. Before each replay we warmed the same spans through a
normal file handle. Four approaches read the same bytes in three rotated
cohorts: mmap, the engine's persistent offset-read store, the engine's
reopen-per-span store, and an experimental read-only control opened with
Windows `FILE_FLAG_NO_BUFFERING`. Hashing the returned bytes forces mapped
pages to be touched. Every replay returned the same SHA-256 digest.

| Replay mode | Device read bytes in each run | Read operations |
| --- | ---: | ---: |
| mmap | 0 / 0 / 0 | 0 / 0 / 0 |
| Persistent offset read | 0 / 0 / 0 | 0 / 0 / 0 |
| Reopen per span | 0 / 0 / 102,400 | 0 / 0 / 2 |
| Unbuffered control | 134,217,728 / 134,217,728 / 134,234,112 | 128 / 128 / 129 |
| Idle, one second | 0 / 76,800 / 65,536 | 0 / 3 / 1 |

The source device was physical disk `0 C:`, a Micron 2500 NVMe with the
pack on NTFS. Windows PDH snapshots record cumulative device read bytes
and operations before and after each replay. They include other device
activity and cannot identify which process caused a particular read. The
three unbuffered controls show that the instrument can detect a transfer
of this size. Reopening the warmed file did not force the 128 MiB transfer
to the device. The engine keeps the historical `cold` aliases for
compatibility and documents their actual buffered semantics.

The probe replays stored spans and does not run inference. Unbuffered
reads bypass the Windows file cache; this does not bypass an SSD controller
cache or measure NAND activity. Collected read time includes hashing and
was not used as a generation benchmark. The original provider bytes are
still a separate quantity from physical storage traffic.

The input hashes and exact spans are in `protocol.json`. With the named
2.9B deployment pack and the correct device instance, run from the root:

```powershell
$out = 'tmp/disk-cache-reproduction'
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/windows_disk_cache_probe.py prepare --instance '0 C:' --out $out
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/windows_disk_cache_probe.py run --out $out
```
