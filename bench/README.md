# Benchmark catalog

This directory is cataloged by purpose. The scripts remain in one directory
for compatibility with existing commands; this catalog separates production
reporting from focused and exploratory experiments.

The project-wide interpretation of the latest results is in
[`../docs/PROJECT_STATUS.md`](../docs/PROJECT_STATUS.md). The reporting contract
is in [`RESULTS.md`](RESULTS.md).

## Canonical production benches

Run these when a result may influence a launcher, preset, or project status.

| Script | Measures | Typical command |
|---|---|---|
| `bench_f1_f3.py` | Real ChatRWKV F1/F2/F3/F4/F5/F6 tiers | `python bench/bench_f1_f3.py --backend chatrwkv --tiers F6,F1,F3` |
| `bench_throughput.py` | Real-model tok/s, RAM, and per-layer metrics | `python bench/bench_throughput.py --heavy` |
| `bench_streaming_matrix.py` | Warmups, repeated samples, cache and stage timing | `python bench/bench_streaming_matrix.py --help` |
| `bench_io_ceiling.py` | I/O ceiling and RAM frontier | `python bench/bench_io_ceiling.py --heavy` |
| `bench_generate.py` | Synthetic resident/partial/streaming regression | `python bench/bench_generate.py --json` |

For an RWKV-7 ChatRWKV CPU comparison, supply the operator's prepared pack
and original checkpoint explicitly. The old local pack weights were removed;
see the [model import guide](../docs/MODEL_IMPORT.md#local-development-with-one-pack)
to build just the pack needed for the benchmark.

```powershell
$env:RWKV_LUT_KERNEL = "c"
$pack = "C:\prepared\rwkv-model.pack"
$checkpoint = "C:\models\rwkv-model.pth"
.\.venv-cpu\Scripts\python.exe bench\bench_f1_f3.py `
  --backend chatrwkv `
  --pack $pack `
  --checkpoint $checkpoint `
  --tiers F6,F1,F3 --max-tokens 16 --samples 2 `
  --prompt "Throughput bench prompt" --strategy "cpu bf16" `
  --io-backend mmap --decode-disk-cache 0
```

Change only the pack and tiers for an A/B comparison. Do not use a different
checkpoint or prompt for the competing pack.

## Focused engineering benches

These answer one mechanism question and must not be combined into a headline
speedup without a separate end-to-end run.

| Scope | Scripts |
|---|---|
| Backend comparison | `bench_backend_compare.py`, `bench_rwkvcpp_quality.py` |
| Weight scheduling | `bench_weight_stationary.py`, `bench_chatrwkv_weight_stationary.py`, `bench_rwkvcpp_weight_stationary.py` |
| Codec quality/size | `bench_compression_ab.py`, `bench_lut_bitwidth_research.py` |
| Packed codec frontier | `bench_rwkv_codec_frontier.py` compares packed LUTs, sub-bit factors, and held-out RWKV histories on existing packs; output is a small JSON report and no replacement pack is written. |
| Packed projection stages | [`profile_packed_projection.py`](profile_packed_projection.py) separates byte upload, unpack, layout and matvec on CPU and Arc. |
| Full-layer LUT2 upload count | [`bench_lut2_layer_batch.py`](bench_lut2_layer_batch.py) compares CPU slab, per-tensor Arc decode, and batched Arc decode for one layer encoded in RAM. |
| On-demand weight expansion | [`bench_weight_expand.py`](bench_weight_expand.py); [research notes and measured Arc/CPU results](../docs/RWKV_COMPRESSION_FRONTIER.md#measure-the-compute-for-storage-trade-off) |
| Trinity layer read and expand | [`bench_trinity_stream.py`](bench_trinity_stream.py); [raw, zlib and one layer of read-ahead](../docs/RWKV_COMPRESSION_FRONTIER.md#trinity-frames-and-read-ahead) |
| Storage/layout | `bench_shard_simulation.py`, `bench_streaming_matrix.py` |
| Context/state | `bench_context_frontier.py`, `bench_state_parking.py` |
| Shadow/cache behavior | `bench_shadow_sel_quick.py`, `bench_io_ceiling.py` |
| CPU optimization A/B probes | `bench_cpu_optimizations.py` (grouped decode, DeepEmbed sidecar/batch paths, state publication, whole-pack zstd); `bench_rwkvcpp_weight_stationary.py` (native shared prefill/decode) |

The CPU optimization probe uses a real uncompressed pack for the storage A/B
and creates disposable synthetic fixtures for the other mechanisms:

```powershell
python bench/bench_cpu_optimizations.py `
  --pack C:\prepared\runtime_pack_2.9b_grouped_quality `
  --repeats 3
```

The latest local run measured 5.05× grouped-U8 decode, 4.63× grouped-LUT2
decode, approximately 19×–1,202× DeepEmbed sidecar lookup improvement across
access patterns, 1.17× two-session DeepEmbed batch wall time with 50% fewer
layer loads, and 2,842.2 ms raw-mmap versus 8,898.5 ms zstd load-plus-read on
the 2.9B pack. These focused numbers are mechanism evidence, not an additive
end-to-end tok/s claim; the zstd result is why raw mmap remains the hot-path
default.

For native rwkv.cpp batch capacity, use `bench_rwkvcpp_weight_stationary.py`.
The latest three-sample 0.1B run matched independent output and measured
2.67 aggregate tok/s for two shared sessions versus 1.34 tok/s independently,
about 2.00× wall-time speedup. It covers native layer-outer/session-inner
prefill and decode on normal files with a warm page cache.

## Profile Albatross CUDA streaming

The [Colab notebook](https://colab.research.google.com/github/Kaboomlolxd/SSD-RWKV-engine/blob/main/bench/albatross_colab.ipynb)
builds a raw RWKV-7 pack and verifies CUDA, finite logits, and reads through
the pack provider before collecting performance results. Run the default
0.1B model first. Use `MODEL_SIZE = "13.3B"` to stream a pinned checkpoint
larger than an L4's 23.7 GB of VRAM. The checkpoint and pack need about
55 GB of runtime disk. The report includes a warm strict-streaming baseline and
trace, a pinned-host slab transfer profile, an optional bounded prepared-layer GPU-cache profile, a
cold baseline, and an optional HTTP trace. Each optimization profile disables
the other optimization so its effect can be isolated. The upstream resident
comparison runs only if the checkpoint file fits in GPU memory. The report
compares greedy token IDs and decode rate with strict streaming and records the
cache's actual retained bytes.

To reproduce the inference profiles on Linux with an existing pack, complete
the [Albatross setup](../docs/BACKENDS.md#nvidia-albatross) and run from the
engine checkout. Choose fresh output names for each run.

```bash
mkdir -p tmp
export ALBATROSS_VARIANT=faster3a_2607
export RWKV_ACCELERATOR_RAW_SLAB=1
python bench/profile_inference.py --pack ./rwkv7-cuda.pack \
  --backend albatross --device cuda --strategy 'cuda fp16' \
  --mode streaming --io-backend pread --warmup 1 --baseline-runs 3 --tokens 4 \
  --deep --io-detail --report tmp/albatross-warm.json --timeline tmp/albatross-warm.trace.json
python bench/profile_inference.py --pack ./rwkv7-cuda.pack \
  --backend albatross --device cuda --strategy 'cuda fp16' \
  --mode streaming --io-backend pread --warmup 1 --baseline-runs 3 --tokens 4 \
  --cold-pack --skip-python --skip-torch --report tmp/albatross-cold.json
```

Run the pinned-slab profile separately with caching disabled:

```bash
RWKV_CUDA_PINNED_SLAB=1 python bench/profile_inference.py --pack ./rwkv7-cuda.pack \
  --backend albatross --device cuda --strategy 'cuda fp16' \
  --mode streaming --io-backend pread --warmup 1 --baseline-runs 3 --tokens 4 \
  --deep --io-detail --report tmp/albatross-pinned.json \
  --timeline tmp/albatross-pinned.trace.json
```

To measure only the bounded prepared-layer cache, unset `RWKV_CUDA_PINNED_SLAB` and set `RWKV_ALBATROSS_GPU_CACHE_BYTES` to a byte limit, for example `2147483648` for 2 GiB. Keep the same prompt, token count, warmup, profiler settings, GPU, and pack as the strict-streaming baseline.

- Compare synchronized baseline wall time, prefill/decode time, and decode
  tokens per second. Keep the GPU, pack hash, prompt, output length, paging
  policy and WKV state mode fixed. Use the traced pass to attribute layout
  conversion, H2D copies, kernel launches, waits, and allocator peaks.
- Logical provider bytes count reads requested by the engine. Linux
  `linux_process_storage_read_bytes` counts process reads from backing
  storage. `--cold-pack` advises eviction immediately before each baseline.
  Check the counter for evidence of storage reads. Subsequent sweeps can
  reuse pages read earlier in the same request.
- Compare greedy IDs across profiler passes and use the resident run's IDs
  and final top-five logits ranks as a short parity check. Release
  qualification still requires sustained quality and performance.

The report and ZIP can be downloaded from Colab or uploaded to a private
Hugging Face dataset. See the [Colab upload setup](../docs/BACKENDS.md#albatross-colab-diagnostics).

## Profile an existing pack

Run `profile_inference.py` to separate uninstrumented request time from Python
call costs and actual Torch device events. It reads the existing pack and
disables decoded disk caches. Use different output names for each run:

```powershell
$python = '.\.venv-xpu\Scripts\python.exe'
$pack = '.\arc_xpu_2.9b_bf16.pack'
& $python bench\profile_inference.py --pack $pack --device xpu --tokens 2 --deep --io-detail `
  --physical-disk '0 C:' --report '.\tmp\arc-profile.json' `
  --timeline '.\tmp\arc-profile.trace.json'
& $python bench\profile_inference.py --pack $pack --device cpu --tokens 2 --deep `
  --physical-disk '0 C:' --report '.\tmp\cpu-profile.json'
```

- **Baseline:** Start here for wall time and tokens/s. Examine each layer's
  host read and staging times, logical provider bytes, and physical disk read
  deltas. ChatRWKV clears prefill layer rows before decode. The Windows counter
  is for the disk as a whole. Run `Get-Counter -ListSet PhysicalDisk` if your
  disk uses another instance. Warm baselines use the existing OS file cache.
  On Linux, use `--cold-pack` with `--mode streaming --io-backend pread` for
  advisory eviction. `--physical-disk` is a Windows option.
- **Python profile:** Self time excludes callees; inclusive time includes them.
  A call into a native library or the GPU driver can appear as a single Python
  entry. This captures the calling thread, so use a system profiler for native
  threads and library internals.
- **Storage detail:** `--io-detail` adds a separate request below the provider
  counters. Compare prefill and token-forward call sizes, p50/p95/max latency,
  calling-thread CPU time, slow offsets, and repeated spans. A repeated span
  can be expected at each model sweep. Calls measure logical store access
  and copying; mmap page faults and drive-wide counters are separate signals.
  For a shorter storage-only capture, add `--skip-python --skip-torch`.

- **Torch profile:** Use the engine markers to locate read, staging, prefill
  and token sampling. Device activity counts the union of recorded kernel and
  copy intervals in the request; overlapping intervals are counted once.
  Where Torch supplies correlations, it also reports the host operation and
  engine stage that issued expensive device work.
  Host time includes submission and waits. Do not add host time, individual
  GPU kernel totals and stage times together. Tracing changes timings, so
  compare speed using the separate baseline.
- **Deep capture:** `--deep` adds host operations by engine stage, hot input
  shapes, and the longest gaps in recorded GPU activity. The stage overlap
  table shows how long each host stage ran with and without recorded GPU work
  on the same clock. Stages can nest and their times are not additive. A gap
  means the profiler recorded no device work; it does not measure hardware
  utilization. The deep Torch trace adds separate markers for raw slab upload,
  per-tensor upload, layer-level plain LUT2 decode, byte-table decode and the
  dispatch path. In the baseline, `weight_decode_ms`, `weight_layout_ms`, and
  `weight_inject_ms` break down host staging where the backend reports them.
  The baseline also records accelerator allocator bytes before and after the
  request and peak allocated/reserved bytes when Torch exposes those counters.
  It records current process RSS and the highest RSS sample observed during
  the request. Accelerator values are allocator counters, not total
  shared-system or physical VRAM use. The report states how many layer loads
  actually used a raw slab, so an enabled option with a size-capped layer is
  not mistaken for an applied optimization. A zero `h2d_ms` is not proof of
  zero transfers; use the device events.
- **Optional timeline:** Open the JSON in a Perfetto viewer to line up CPU
  markers and GPU work. It exports at most 12,000 events, sampled across the
  request. The JSON summary analyzes all captured events and reports how many
  were omitted from the timeline.

For the full in-process service route, run `profile_system.py` against an
existing pack. It includes the HTTP body read, JSON parsing, admission,
scheduler wait, generation dispatch, response formatting, and socket write,
plus Python hotspots, Torch host/device activity, allocator memory, engine
metrics, startup CPU hotspots, and optional physical-disk deltas. The profile
starts after the HTTP request line and headers have been parsed. It uses one
loopback request and writes only the requested JSON report:

```powershell
& $python bench\profile_system.py --pack .\arc_xpu_0.1b.pack --device xpu `
  --tokens 2 --report .\tmp\arc-system-profile.json `
  --timeline .\tmp\arc-system-profile.trace.json
& $python bench\profile_system.py --pack .\arc_xpu_0.1b.pack --device cpu `
  --strategy 'cpu bf16' --tokens 2 --report .\tmp\cpu-system-profile.json
```

This path profiles the single-process service and does not create a worker
pool. It does not profile Python work inside spawned worker processes; use a
process-aware system profiler for that case. The trace setup and analysis add
time after the HTTP response is written, so compare `handler_wall_s`, not the
whole script duration, with unprofiled service latency. It runs one unprofiled
warmup and two unprofiled baseline requests by default so first-use setup and
ordinary service latency are recorded beside the captured request. Set
`--warmup 0` to capture the cold request. Service stage percentiles also flow
into `/health` and `/metrics`; the live service keeps the latest 512 samples
per stage. Engine request metrics split residency boundary, setup, prompt
tokenization, backend execution, and finalization. Prompt tokenization is
inside setup, while residency boundary and finalization sit outside the
legacy `total_wall_s` field.

The latest [Arc](results/profile_system_arc_0.1b_default_v1_20261126.json)
and [CPU](results/profile_system_cpu_0.1b_default_v1_20261126.json) captures
use the same existing 0.1B pack and one generated token. Each used one warmup
and four unprofiled HTTP baselines; both produced the same text and read 363
MB logically. The older two-sample [Arc](results/profile_system_arc_0.1b_steady_v3_20261126.json)
and [CPU](results/profile_system_cpu_0.1b_steady_v3_20261126.json) reports
are retained for their trace and startup comparison. That Arc trace recorded
2,847 events in a 776 KB [bounded timeline](results/profile_system_arc_0.1b_steady_v3_20261126.trace.json).
A separate [first-request capture](results/profile_system_arc_0.1b_first_request_20261126.json)
found 23 device-module creation calls that were absent after warmup. Startup
profiles attributed about 2 s to RWKV's tokenizer trie construction. Trace
finalization and analysis add seconds after the handler returns; use the
unprofiled baseline for latency and the trace for attribution.

| 0.1B pack, one output token | Arc | CPU |
|---|---:|---:|
| HTTP request median (four baselines) | 0.494 s | 0.501 s |
| Median output tokens per HTTP second | 2.03 | 2.00 |
| TTFT | 0.293 s | 0.259 s |
| Prefill / decode | 0.286 / 0.200 s | 0.257 / 0.209 s |
| Layer read / staging / compute sums | 18 / 49 / 120 ms | 46 / 10 / 88 ms |

The layer sums cover recorded layer rows; they overlap with prefill/decode
timings and are not a partition of request wall time. ChatRWKV reports one
set of layer rows while `streamed_bytes` covers both prefill and decode, so
the report keeps those byte totals distinct.

For a regression comparison, keep the pack, prompt, device, thread count and
warmup fixed and change one setting at a time. Check token IDs, then compare
logical bytes and layer counts before interpreting timing. For example,
extra logical reads with the same output can indicate lost cache hits or
duplicate prefetch. Large gaps between kernels alongside high host read
time point to the provider, while costly device kernels with little host
wait point to the compute path. Use `--skip-python --skip-torch` and
`--baseline-runs 4` for a cheap repeat of uninstrumented timings.

For dense ChatRWKV comparisons, `RWKV_STREAM_WEIGHT_BORROW=0` isolates
attachment copies, and `RWKV_STREAM_WEIGHT_VIEWS=0` forces canonical
contiguous projections on CPU. Use `RWKV_STREAM_WEIGHT_VIEWS=1` only to probe
the experimental Arc layout. `RWKV_XPU_TILED_TRANSPOSE=0` restores the older
untiled Arc copy for A/B measurements or a tight device memory budget.
`--io-backend pread` compares explicit reads against the default mmap reader
using the same pack. `RWKV_XPU_REUSE_HOST_SPAN=0` disables writable host-span
reuse on Arc, while `RWKV_CPU_REUSE_HOST_SPAN=0` disables it on large dense
CPU layers (the default CPU minimum span is 64 MiB). For an A/B run on
Windows, clear these environment overrides after the comparison. Each
profile uses a new report path and does not write a model or decoded cache.

### Local 2.9B profiling findings

The latest integrated HTTP-to-engine capture uses the same existing raw BF16
pack and prompt, with one generated token, one warmup, and four unprofiled
baseline requests per device. Arc uses the new default 192 MiB one-transfer
layer cap; CPU reuses a host span for layers at least 64 MiB. Both returned
the same token in every request. These are warmed single-token snapshots.

| 2.9B pack, one output token | Arc 140V | CPU (8 Torch threads) |
|---|---:|---:|
| Median HTTP request time (four baselines) | 1.93 s | 2.04 s |
| Median per-request output throughput | 0.519 tok/s | 0.491 tok/s |
| Median engine prefill / decode | 0.95 / 0.98 s | 1.05 / 0.96 s |
| Median TTFT | 0.96 s | 1.05 s |
| Layer read / staging / compute sums | 379 / 416 / 149 ms | 316 / 323 / 253 ms |
| First unprofiled warmup request | 5.54 s | 4.56 s |
| Peak process RSS during profiled request | 10.11 GB | 7.15 GB |

With four output tokens, the same prompt and device settings produced the same
text on both devices. Their warmed medians were close, with CPU slightly
ahead in this sample:

| 2.9B pack, four output tokens | Arc 140V | CPU (8 Torch threads) |
|---|---:|---:|
| Median HTTP request time | 5.57 s | 5.35 s |
| Median output tokens per HTTP second | 0.718 tok/s | 0.748 tok/s |
| Median prefill / decode | 1.20 / 4.38 s | 1.16 / 4.10 s |
| Layer read / staging / compute sums | 1,769 / 1,796 / 717 ms | 1,380 / 1,313 / 1,068 ms |
| Logical provider bytes per request | 26.13 GB | 26.13 GB |
| Physical disk counter delta for the traced request | 199 MB | 3 MB |

Those physical deltas were sampled on the same `0 C:` disk around the traced
request; the counter is system-wide and can include unrelated traffic. The
request logically touched 26.13 GB, but most spans came from Windows' mapped
file cache. So the measured `read_ms` is largely mmap-page access and host
buffer copying, not 26 GB fetched from NAND. In the Arc trace, device work
covered 4.98 s: 2.40 s in copies and 2.59 s in kernels. It loaded 160 layer
spans (32 layers across prefill and four token forwards), issuing one
163 MB upload per span and transposing six projection matrices per layer
load. The profiler attributed about 2.39 s to those uploads and about 2.00 s
to the two-stage transpose copies. This repeated movement, plus small serial
RWKV operations, limits the Arc advantage on this workload.

The engine's layer `compute_ms` is host-side elapsed time around the forward
calls; XPU work can be asynchronous. It is not a GPU-kernel timer. Use Torch
device events for Arc kernel/copy time and the layer field for CPU-side
accounting.

Partial residency is a measurable intermediate point between full streaming
and holding the whole model: the [2.9B Arc profile](../bench/results/xpu_arc140v_partial_residency_20261126.json)
kept 11 layers in about 2.63 GB and raised median three-token decode from
0.357 to 0.547 tok/s, with matching IDs and fewer logical bytes. It still
uses meaningful shared memory; see the [compression notes](../docs/RWKV_COMPRESSION_FRONTIER.md#partial-residency-on-arc)
for the sample limits and next measurement.

The read, staging and compute values sum recorded layer rows, not whole-request
wall time. In the profiled Arc request, device events were active for 1.43 s:
0.70 s in copies and 0.73 s in kernels. The captured handler took 2.47 s on
Arc and 2.09 s on CPU, so use the unprofiled request table for speed. The
[Arc report](results/profile_system_arc_2.9b_default_slab_steady_v1_20261126.json)
and [CPU report](results/profile_system_cpu_2.9b_reuse_span_v1_20261126.json) contain
service spans, engine stages, per-layer timings, memory and output checks.
The four Arc baseline requests ranged from 1.85 to 2.45 s; CPU ranged from
1.89 to 2.19 s. Output throughput varied across this short sample, so these
numbers describe this run rather than sustained generation.

The deeper trace narrows the next work: on Arc, the copy count fell from
2,116 to 64 host-to-device transfers, one per layer load. Their profiled
device time was 0.70 s; two `prepare_layout` copy kernels still account for
about 0.53 s. On CPU, `read_layer_span` accumulated 0.60 s of self time in
the profiled request, compared with 0.40 s in `aten::mm`. These are instrumented call
totals and can overlap; they explain where to investigate, not a partition of
the unprofiled request. The service and engine stages confirm that HTTP
parsing, scheduling and response writing are tiny beside model execution.

For context, the separate two-token streaming capture below was taken earlier
and has different cache and timing conditions. Its rates should not be mixed
with the aligned single-token table above.

The [CPU](results/profile_cpu_2.9b_streaming_20261126.json) and
[Arc 140V](results/profile_arc_2.9b_streaming_20261126.json) reports use the
same raw BF16 pack, prompt, and two greedy tokens in strict mmap streaming.
Each used one warmup and one uninstrumented measurement. All passes
produced the same token IDs. The Arc physical disk counter covered all disks;
the CPU run used the pack's disk (the only enumerated physical disk).

| Uninstrumented request | CPU (8 Torch threads) | Arc |
|---|---:|---:|
| Wall time, including prompt | 29.24 s | 10.62 s |
| End-to-end output throughput (2 tokens / request wall) | 0.068 tok/s | 0.188 tok/s |
| Decode throughput (2 tokens / decode wall) | 0.105 tok/s | 0.290 tok/s |
| Prefill wall time | 10.22 s | 3.69 s |
| Decode wall time | 19.02 s | 6.89 s |
| Decode layer read time on host | 3.50 s | 2.98 s |
| Decode layer staging/layout time on host | 10.41 s | 2.25 s |
| Logical provider bytes, including prompt | 15.68 GB | 15.68 GB |
| Physical disk read counter delta | 48 MB | 79 MB |

The pack was largely served from the OS file cache in these warm requests.
The CPU Torch trace attributed 13.14 s, including prompt processing, to setting
up weight layouts. The Arc trace measured 3.81 s of recorded device activity,
including 2.06 s of memory copy events and about 1.41 s in one layout copy
kernel. The same trace recorded only about 0.25 s in the named GEMM kernel.
A [separate attribution pass](results/profile_arc_2.9b_copy_attribution_20261126.json)
confirmed that the layout copy kernel is issued by `prepare_layout`, which
calls `prepare_rwkv7_tensor_for_z`. That function materializes six transposed
projections per ordinary block on every strict layer sweep. This makes
weight layout and staging targets for the follow-up below.

| Follow-up on existing dense BF16 packs | Outcome |
|---|---|
| [CPU layout and borrowing A/B](results/profile_cpu_2.9b_weight_views_ab_20261126.json) | Median decode for two generated tokens went from 21.72 s to 6.28 s. Both settings generated the same IDs and requested 15.68 GB of logical reads including prefill. Two measured samples per setting after warmup. |
| [CPU deep capture](results/profile_cpu_2.9b_deep_default_20261126.json) | One traced request spent 2.65 of 3.83 s inside layer reads (prefill plus one decode step) and only 30 ms in layout preparation. |
| [Arc canonical layout A/B](results/profile_xpu_2.9b_io_copies_20261126.json) | Borrowing cut decode attachment from about 12 ms to 1–2 ms. Whole-request and decode time varied across the two samples per setting. All eight requests produced the same ID and requested 10.45 GB of logical reads. `pread` had the lowest request median in this run, but decode itself was slower than mmap. Slab uploads remain optional. |
| [Arc untiled deep capture](results/profile_arc_2.9b_deep_default_20261126.json) | Over a 7.30 s trace, six layout copies per sweep per layer took 3.41 s of device time, host-to-device copies took 0.83 s, and GEMMs took 0.16 s. Of the 3.90 s in provider reads, 1.37 s had no recorded device activity. Reads and device work overlap. |
| [Arc tiled transpose A/B](results/profile_arc_2.9b_tiled_transpose_ab_20261126.json) | With borrowing and canonical strides in both cases, median decode went from 7.12 s to 5.51 s and median request time from 10.08 s to 8.37 s. Two samples per case after one warmup each; IDs and logical bytes matched. The tiled copy produced equal values and strides on the three hot shapes. |
| [Arc tiled deep capture](results/profile_arc_2.9b_deep_tiled_20261126.json) | Device layout copies fell to 0.72 s. Provider reads took 3.58 s, with 3.48 s having no recorded device work. Host-to-device copies still took 0.79 s. |
| [Arc strided layout A/B](results/profile_xpu_2.9b_weight_views_ab_20261126.json) | Median decode went from 7.51 s to 6.13 s on the 2.9B prompt. The [0.1B quality probe](results/profile_weight_views_quality_20261126.json) found a greedy divergence in one of four Arc prompts. Arc continues to use canonical strides by default. The CPU comparison matched all four prompts; logits and recurrent state were not bit identical. |

These short captures prioritize the next investigation; they do not qualify
sustained throughput or output quality. The whole-drive Arc counters in the
canonical comparison recorded only 3–22 MB of physical reads per request.
Provider read time in this regime mostly measures obtaining data from the OS
file cache, including copying and memory management.

The Arc tiled transpose applies only to large ordinary dense BF16 streaming
projections. It preserves the final contiguous layout and uses one
temporary projection-sized device buffer (up to 52.4 MB for the measured
model). Older copy, strided view, and slab upload comparisons are separate
experiments; their gains are not additive.

For repeatability checks, use `--deterministic --baseline-runs 4`. In a
[separate 0.1B Arc probe](results/profile_arc_canonical_repeat_20261126.json),
the first greedy token varied in 3 of 10 identical requests with both copy
optimizations and strided views off. With Torch deterministic operations
requested it matched across all 10 runs. This option is local to the
profiler and can change timing, so keep it the same on both sides of an A/B.

On Windows the Torch pass runs in a worker process. If the installed PyTorch
profiler exits with `0xC0000409` at shutdown, the supervisor reports it and
retains the completed trace report when the output IDs match the baseline.
Use `--skip-torch` for timings without device events.

### Follow-up: Arc host reads

The [store trace](results/profile_arc_storage_detail_20261126.json) resolved
the full 10.45 GB for one 2.9B request into 32 prefill and 32 token-forward
reads. The same 5.23 GB of ranges was read twice. The drive counted only
56 MB of reads in that pass. The p50 layer call took about 57–59 ms.

Dense synchronous Arc mmap now reuses a writable host span for blocking
uploads; the old path allocated and filled a new span at every layer.
In the [mirrored A/B](results/profile_arc_host_span_ab_20261126.json), the
median request fell from 5.94 s to 2.23 s (1.90 s to 0.41 s in decode reads).
IDs and 10.45 GB in logical reads agreed. The scratch buffer used 163.4 MB
of host RAM. Reuse is capped at 256 MiB per span and bypassed for other
stores, shadow reads, prefetch, and retained layer paths. Physical traffic
varied by sample, so this is warm workload evidence. A [separate deep
capture](results/profile_arc_reused_span_deep_20261126.json) matched the
IDs across a two-token baseline, store trace, and Torch trace.

### Arc read-ahead and transpose-tile follow-ups

An Arc read-ahead probe on the 2.9B pack found that one raw layer prefetch
could serve all 62 layer loads in a two-token request, but made the warmed
median request slower: **5.93 s** with read-ahead off, **10.32 s** with
read-ahead and per-tensor staging, and **8.27 s** after allowing the raw slab
upload during prefetch. Median layer staging was 1.44 s, 5.54 s and 4.23 s,
respectively; IDs matched in every run. It reduced measured host read time
while adding shared-memory read/copy contention. Raw prefetch stays off for
the non-retained streaming path. Reports:
[off](results/profile_arc_2.9b_prefetch_off_ab_20261126.json),
[read-ahead](results/profile_arc_2.9b_prefetch_on_ab_20261126.json), and
[read-ahead with slab](results/profile_arc_2.9b_prefetch_on_slab_ab_20261126.json).

The 2.9B Arc transpose-tile sweep did not support changing the default
64-element tile. Tile 32 looked faster in its first run but lost that lead in
the repeat; tile 64 was faster in the repeated pair. Tiles 128 and 256 were
slower in this sample. All sizes produced the same two token IDs. The existing
64-element path stays in place. See the [tile reports](results/profile_arc_2.9b_tile32_20261126.json),
[repeat](results/profile_arc_2.9b_tile32_repeat_20261126.json),
[64 repeat](results/profile_arc_2.9b_tile64_repeat_20261126.json),
[128](results/profile_arc_2.9b_tile128_20261126.json), and
[256](results/profile_arc_2.9b_tile256_20261126.json).

The partial-mode slab probe reduced the four-token device upload event count
from roughly 3,300 per request to about 100, but it did not establish a stable
end-to-end gain. With four tokens, the four-sample median moved from 10.67 s
to 9.62 s; with two tokens it moved from 2.56 s to 3.25 s. The traces also
showed higher total device-copy time with the large slab. The automatic slab
therefore remains streaming-only; partial can still be profiled with an
explicit slab override. See the [partial no-slab report](results/profile_arc_2.9b_four_token_partial_current_20261126.json),
[partial slab report](results/profile_arc_2.9b_four_token_partial_slab_20261126.json),
and [two-token partial slab report](results/profile_arc_2.9b_two_token_partial_slab_20261126.json).

The [current four-token device traces](results/profile_arc_2.9b_four_token_stream_deep_20261126.json)
show where the remaining Arc time goes in streaming mode: about **2.17 s**
of device copies for 160 full-layer uploads, **1.40 s** for the tiled layout
copies, and **0.39 s** in the named GEMM kernels. The corresponding partial
trace without slab used 3,300 small device copies across 20 streamed layers;
it reduced the overall device-active interval but did not consistently reduce
unprofiled request latency. Enabling a slab in partial mode cuts the copy
count to 100 per request, but the copy time increased in that trace and the
unprofiled speed result varied by output length. The [partial trace](results/profile_arc_2.9b_four_token_partial_deep_20261126.json)
and [partial slab trace](results/profile_arc_2.9b_four_token_partial_slab_deep_20261126.json)
support keeping that choice explicit until a longer repeat establishes a
benefit.

## Exploratory benches

`bench_out_there.py` and `bench_additive_opportunities.py` are idea-screening
tools. Their output is useful for prioritization but is not a production
baseline. New one-off experiments should have a clear question, an explicit
gate, and a JSON output schema.

### LittleBit on RWKV-7

[`bench_littlebit_ffn.py`](bench_littlebit_ffn.py) tries the Dual-SVID
initialization and residual path from [LittleBit](https://arxiv.org/abs/2506.13771)
on one RWKV-7 block's key and value projections. It runs the factors directly
with two Torch matmuls per projection; there is no dense weight reconstruction
or custom binary GPU kernel. The paper's quality results require quantization
aware distillation, which this initialization-only probe does not run.

```powershell
& .\.venv-xpu\Scripts\python.exe bench\bench_littlebit_ffn.py `
  --pack .\arc_xpu_0.1b.pack --device xpu --block 5 --rank 192 `
  --residual-rank 128 --factor-dtype bf16 --trials 4 `
  --quality-prompt 'The capital of Canada is' --quality-prompt 'def factorial(n):' `
  --save-factors .\tmp\littlebit-rwkv7-0.1b-block5-r192-r128.pt
```

Omit `--save-factors` to leave no factor file, or replace it with
`--load-factors FILE` to reuse a saved fit. Loading checks the manifest and
hashes of both source matrices once. The original pack stays on disk; the
streaming comparison skips those two matrices in subsequent sweeps.

The [Arc rank 192+128 run](results/littlebit_ffn_arc_0.1b_rank320_20261126.json)
saved a 494,335-byte file and kept 4.92 MB of unpacked BF16 factors on the GPU.
It skipped 66.1 MB of logical provider reads per six-token request and measured
7.13 vs 6.42 decode tokens/s (four warm samples per case). All three prompt
probes changed their top prediction, and the generated IDs diverged. The
reported 0.575 bits per weight counts the packed factor payload for the two
selected matrices; it is a projection ratio, not a model compression ratio.
These results support keeping this as a benchmark experiment.

See the [sub-bit RWKV experiments](../docs/RWKV_SUBBIT.md) for the bipolar
codebook, activation weighting, and ternary control on the same FFN pair.
The [LittleBit-2 probe](../docs/RWKV_COMPRESSION_FRONTIER.md#a-local-littlebit-2-initialization-check)
compares `--alignment-steps 8` with the original initialization at the same
factor size.
The [paper-budget reruns](../docs/RWKV_SUBBIT.md#rerun-at-the-papers-target-budgets)
also compare NanoQuant LB-ADMM and a same-budget RWKV residual hybrid.
For the NanoQuant/ShamAN frontier, `bench_rwkv_codec_frontier.py` also has
`shaman_diag:BPW` as a diagonal-curvature ablation. Its
`--magnitude-power-iterations` option controls rank-one scale projection
iterations (default 12); the recorded four-iteration runs changed KL/state
and history NLL in opposite directions, so the default was retained. See the
[solver ablation results](../docs/RWKV_COMPRESSION_FRONTIER.md#solver-ablations-diagonal-shaman-and-binary-scale-iterations).

## Results and archival rules

- Put reproducible JSON in [`results/`](results/) with a dated name.
- Put reusable benchmark helpers in `bench/`; do not put one-off application
  scripts there.
- Put stale scripts, superseded reports, and abandoned experiments in
  [`../archive/bench/`](../archive/bench/) after checking references.
- Keep raw application reports outside the engine repository or summarize them
  in `docs/PROJECT_STATUS.md`; do not let them silently become engine baselines.
- Every new result must state whether its tok/s is decode-only or end-to-end.
