# Compact-pack deployment measurements

The protocol and six input windows were frozen before scoring on 12 November
2026. This study evaluates the existing 2.9B grouped-U8 g32 artifact through
the native layer-streaming path. Native FP16 and Q4_K are resident comparators.
Each configuration scores the same 384 targets, with 64 context tokens and
64 scored targets in each of six windows. The windows do not overlap the
recorded October small/large windows or November component windows.

## Recorded quantities

- Per-target teacher-forced loss, greedy prediction and top-ten predictions.
- Complete window token IDs, source file hashes and token hashes.
- Native and pack file sizes and hashes, complete engine Python source
  hashes, native binding hashes and DLL identity.
- Three fresh-process timing replicates per configuration in rotating order.
  Each process measures load, a first request and a repeated request. Both
  requests produce exactly 16 tokens from the same prompt.
- Windows process current and peak working set, private commit, and 25-ms
  memory samples during load and requests. Samples retain their phase.
- Complete engine request metrics and generated token IDs.

`protocol.json` defines the experiment. `windows.json` binds the inputs.
`quality_*.json` and `timing_*.json` are complete native records. The matching
`.partial.json` files retain progress and are not analysis inputs. Each job
has a complete stdout/stderr log. `analysis.json` is derived from the complete
records. `evidence_hashes.json` binds the final JSON set.

## Execution and interpretation

The runner clears inherited RWKV tuning variables. OMP, MKL, OpenBLAS and the
native backend each use four threads; PyTorch uses four intra-op threads and
one inter-op thread. The streaming row disables the provider's decoded layer
cache, the native layer cache, prefetch, prefix caching and persistent decoded
disk caches. It retains dense FP32 embedding and vocabulary-head globals.

Each timing process reads its active files sequentially before loading.
These are warm-file experiments. The protocol records first and repeated
request time separately. The sampled memory and operating-system peak are
whole-process working-set observations. They include resident mapped pages
and do not measure system-wide page-cache occupancy or a minimum RAM limit.
Other processes may affect timing; three replicates are descriptive.

The resident rows open the same compact manifest and mapping to keep the
engine API and metadata constant. They execute their native checkpoint and
do not consume the compact payload. The runner checks that their provider
streamed-byte counters are zero. The streaming row uses the FP16 native file
to construct the layer plan and the compact pack for its weights. Consequently
the 3.690-GB compact payload is not the complete installation size. The
current command also requires the 5.899-GB native file. Do not turn active
weight-payload compression into a claim of a smaller installed package.

Loss differences and bootstrap intervals concern these six windows from
three previously used files. They do not establish full-corpus perplexity,
task quality, equivalence, commercial return, power savings, physical SSD
traffic, service-level guarantees or cross-machine performance.

## Reproduce

From the repository root, use a new output directory. Existing completed
evidence is never overwritten.

```powershell
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/practical_deployment.py prepare --output-dir tmp/practical-new
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/practical_deployment.py run --output-dir tmp/practical-new
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/practical_deployment.py analyze --output-dir tmp/practical-new
```

To analyze the saved record without native inference, copy `protocol.json`,
`windows.json`, the three complete `quality_*.json` files and nine complete
`timing_*.json` files into a new directory, then run `analyze` there. NumPy is
required; checkpoints, PyTorch and the native library are not loaded by that
command. The frozen runner hash must match the protocol. Its native commands
also validate every recorded input identity before execution.
