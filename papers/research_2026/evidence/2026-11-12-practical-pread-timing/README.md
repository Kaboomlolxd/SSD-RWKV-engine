# Pread request and working-set measurements

This protocol was frozen before its three request-timing replicates, after
the original pread quality pass was stopped. The original protocol and
deviation are retained in the adjacent `2026-11-12-practical-pread/` folder.
Only one complete 64-target window is available as a numerical diagnostic
for pread. The parent mmap study supplies the complete 384-target quality
comparison for the g32 representation.

The three fresh processes use the parent runner and identical native model,
pack, prompt, output length, thread settings and cache settings. The changed
configuration is `io_backend=pread`. That change also changes buffer
ownership: the native backend must handle transient read buffers instead of
borrowing stable mapped payloads. Each process records load, first and
repeated 16-token requests, complete engine metrics, process current/peak
working set and 25-ms memory samples.

`analysis.json` checks all three timing records and pairs every target in the
single saved diagnostic window with its mmap reference. It explicitly keeps
the diagnostic scope at 64 targets. The I/O cohorts run consecutively and
are exploratory. Process working set excludes the system-wide page cache.
It is neither minimum device RAM nor a physical SSD traffic measurement.

Across the three processes, median load, first request and repeated request
take 7.166, 89.489 and 75.976 seconds. Median peak process working set is
2,875,404,288 bytes and median peak private commit is 4,820,869,120 bytes.
Relative to the earlier mmap cohort, peak working set is 54.95% lower and
repeated-request time is 5.91 times as long. All 64 saved target records match
the mmap reference exactly; all within-process request repeats generate the
same token IDs. Exact medians, ranges and source checks are in `analysis.json`.

Use a new output directory:

```powershell
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/practical_pread_timing.py prepare --output-dir tmp/pread-timing-new
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/practical_pread_timing.py run --output-dir tmp/pread-timing-new
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/practical_pread_timing.py analyze --output-dir tmp/pread-timing-new
```

The wrapper reads the published parent and diagnostic folders. The native
commands validate all source and model identities before execution. Saved
record analysis does not load the native library or model weights. Existing
complete output files are never overwritten.
