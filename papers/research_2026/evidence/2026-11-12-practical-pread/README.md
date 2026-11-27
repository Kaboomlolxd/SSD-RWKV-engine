# Read-interface extension

## Recorded status

The planned quality pass was interrupted after one complete 64-target
window. That window took 303.62 seconds, compared with 50.87 seconds under
mmap, and its target records matched. No timing jobs under this protocol
ran. `deviation.json` records the interruption, rationale and hashes. The
separate `../2026-11-12-practical-pread-timing/` protocol completes the request
and memory comparison. Do not report this folder as a completed 384-target
extension. The commands below describe the original full protocol.

This is a single-axis extension of the adjacent compact-pack study. Its
protocol was frozen after the parent mmap quality results and early timing
replicates were known, and before any pread candidate execution. It is an
exploratory implementation comparison, with the selection chronology recorded.

The extension changes `EngineConfig.io_backend` from `mmap` to `pread`. It
uses the same grouped-U8 g32 pack, native file, evaluator, six input windows,
384 targets, thread settings, disabled caches and request workload. The
parent runner executes one fresh quality process and three fresh timing
replicates. The extension protocol hashes both scripts and the unchanged
engine and input files. The parent study remains unchanged.

`analysis.json` pairs every saved target record with the parent mmap record,
recomputes the loss means and summarizes all three timing replicates. Lower
process working set can reflect file-backed pages remaining in the system
cache rather than the process's mapping. It does not establish lower
system-wide memory demand, minimum device RAM, energy saving or physical
storage traffic. The two I/O modes were measured in consecutive cohorts, so
time drift can affect their descriptive timing comparison.

## Reproduce

The parent protocol and quality result must exist before preparing this
extension. The parent `analysis.json` must exist before analyzing it. To use
a different parent location, adapt the wrapper's `PARENT` constant in a new
copy and freeze a new protocol. Preserve the published runners and records.

```powershell
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/practical_io.py prepare --output-dir tmp/pread-new
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/practical_io.py run --output-dir tmp/pread-new
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/practical_io.py analyze --output-dir tmp/pread-new
```

Native commands use the original `practical_deployment.py` runner. The
`practical_io.py` wrapper freezes the extension and checks the paired saved
records. Existing complete output files are never overwritten.
