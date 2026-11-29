# Project status

This is the current source of truth for what the SSD engine can do, what has
been measured, and what should be used for the talking application. Historical
ideas and exploratory results remain available, but they are not production
recommendations unless they appear in the tables below.

For the full architecture/path matrix, working-tree risks, and production
readiness decision, see [`REPOSITORY_AUDIT.md`](REPOSITORY_AUDIT.md). This file
remains the shorter recommendation page.

Updated: 2026-11-28

## Local development setup

The workspace keeps one `.pth` checkpoint each for 0.01B, 0.1B, and 2.9B.
Previous pack weights, GGML conversions, and bulky study outputs were removed.
Build the smallest pack needed for the work using the
[model import guide](MODEL_IMPORT.md#local-development-with-one-pack).
Measurements below describe the original runs; their artifact names identify
what was measured and do not imply the weights are still on disk.

## 25 November service follow-up

A new local HTTP study exercises the OpenAI-compatible completion API on the
standard RWKV-7 0.1B BF16 pack with 1, 2 and 4 spawned ChatRWKV CPU workers.
At four simultaneous requests, four workers reached 2.20 aggregate tok/s
versus 1.27 for one worker; at eight simultaneous requests, 2.03 versus 1.36.
All 45 measured requests per configuration returned four generated tokens,
outputs matched exactly across worker counts, and no requests failed or were
rejected. Four workers used about 4.03 GB total worker RSS, compared with
1.03 GB for one. This is fixed-wave, warm-cache evidence on one host; it is not
a service-level objective or a total-system-memory guarantee. Full results
and limitations are in
[`papers/research_2026/evidence/2026-11-25-http-workers/RESULTS.md`](../papers/research_2026/evidence/2026-11-25-http-workers/RESULTS.md).

The study exposed zero-token metrics on the worker-backed `generate_tokens()`
path. The request boundary now records the actual returned token-list length;
the corrected HTTP run verified both response usage and server totals. It
also showed that the prior manifest-based ChatRWKV CPU estimate (0.552 GB per
worker) was low relative to approximately 1.01 GB observed RSS. A local
backend-specific allowance now estimates 1.089 GB per worker for the measured
pack. This is an admission estimate, not an enforced memory limit; additional
host/model measurements are still needed for a general worker memory claim.

## Current recommendation

The default compact profile is the promoted grouped-U8 policy selected by the
operator's prepared pack and manifest-bound certificate. It keeps non-matrix
control tensors dense and groups the large matrices. The certificate accepts
only its exact declared checkpoint, tokenizer, prompts, and artifact hashes;
long-run held-out generation qualification remains open. A previous larger
group candidate exceeded the configured KL gate, so grouped quantization is
not a blanket quality guarantee.
The former all-LUT2 reproduction pack has been removed after its
embedding/head representation failed the application quality gate. The
grouped pack is the quality-preserving compact direction, but it is not a
15 tok/s CPU solution on this machine: BF16 resident remains the speed/quality
baseline when the full checkpoint fits in RAM.

The current CPU path is release-safe within the tested model/pack boundary:
the four-way ChatRWKV/rwkv.cpp conformance harness passes exact greedy
token/text parity on the 0.1B model used for validation, including provider streaming;
that fixture's minimum native top-10 overlap is 0.90, KL stays below 0.005,
and relative state error stays below 0.016. Separately, the current 2.9B
grouped-U8 g32 certificate covers three prompts plus eight teacher-forced
autoregressive positions per prompt and reports minimum top-10 overlap 0.90,
maximum KL 0.0109365, and maximum state relative L2 0.0341558. Those values
are certificate evidence for the declared short-smoke scope, not broad
held-out or free-running quality qualification. The mixed-codec QKV fast path
is enabled and the short-prompt prefill regression is fixed.

The native rwkv.cpp layer ABI also supports CPU layer-outer/session-inner batch
prefill and decode. On the real 0.1B pack, two warm sessions generating four tokens each
measured 2.67–3.27 aggregate tok/s versus 1.34–1.60 tok/s independently, with
exact greedy output parity. This is shared-scheduling capacity evidence, not a
single-session latency or physical-SSD claim.
Treat the measured tok/s below as local CPU evidence, not a hardware-independent
SLA.

For non-resident grouped-U8 packs, `rwkvcpp` now selects the native CPU SG8
graph automatically. The complete 2.9B matrix pack uses packed-only GGML
residency, with embedding/head included in the provider upload and dense
storage retained only for small controls. This removes the large dense matrix
payload from the native skeleton, but the native U8 route remains a
qualification-bound compact path rather than a general quality guarantee.
The historical larger 2.9B g64 native one-prompt recheck remains outside the
current short-smoke certificate: its top-10 overlap was 0.80, relative state
L2 0.0176, and KL 0.0754 against the dense reference. The configured KL gate
is 0.05; the current g32 smoke improves that short diagnostic, but larger
grouped-U8 measurements below remain performance/ABI evidence rather than
long-run generation qualification.

The native layer ABI now has transient and provider-owned persistent dense
borrowing, plus explicit eviction invalidation. This removes the dense
upload-copy from eligible bounded-provider paths without turning strict F1 or
an mmap-only temporary view into a hidden full-model cache.

Release preflight now reports a deterministic pack identity, codec/layout,
source checkpoint hash (and verifies a declared match), tokenizer fingerprint,
and native library/bridge ABI identity. A published multi-artifact bundle and
clean-checkout model smoke remain release-operations work.

The CPU packer also supports an opt-in whole-pack zstd cold-storage variant
(`--compress zstd`). It keeps logical tensor offsets stable and expands once
into host RAM at load. On the current 2.9B grouped pack, the benchmark reduced
the physical weights file from 3,689.8 MB to 3,128.8 MB, but made the
three-repeat load-plus-full-read probe slower (8,898.5 ms vs 2,842.2 ms), so
uncompressed mmap remains the default for hot packs.

The qkv/DEA DeepEmbed reference now supports shared-layer prompt prefill and
decode: each ordinary layer is loaded once and then applied to every session
state while sidecar lookup rows remain session-specific. The maintained
two-session, six-step CPU probe matched independent logits and recurrent
states exactly, ran 1.17x faster, and reduced layer loads by 50%; focused
multi-layer regression probes have measured 1.28–1.75x. This is a capacity
optimization for the reference path; the production fused qkv/DEA path and
broad real-model quality qualification remain open.

Uncontrolled generation now elides intermediate recurrent-state publication and
copies the final state/logits once per request; controlled generation retains the
pre-token snapshots required for callbacks, cancellation, and deadlines. The
latest local 64-token probe measured 5.758 ms per 2.9B-like avoided copy, or
roughly 368.5 ms of copy work avoided. The bounded native rwkv.cpp layer path also has an explicit
`RWKVCPP_NATIVE_LAYER_PACKED_HEAD=1` memory-saving mode. It remains opt-in: the
measured packed vocabulary projection was about 34.4 ms versus 21.6 ms for the
dense BLAS head.

## Latest 2.9B CPU comparison

The grouped result below comes from the real `InferenceEngine` path, while the
16-token parity run uses the same checkpoint and pack for both resident and
pack-streaming reference calls. Auto warming and explicit F3/strict mode have
different cold-start tradeoffs, so both are recorded.

| Configuration | Result | Tracked weights | Interpretation |
|---|---:|---:|---|
| Normal BF16 resident | **~2.34 tok/s** | ~5,895 MB | Existing quality/speed baseline |
| Existing all-LUT2, F1/F3 | **0.27–0.54 tok/s** | ~2,037–2,226 MB | Archived; application quality failed |
| Grouped quality, auto warm | **~1.36 tok/s end-to-end** | 671 MB `z` + ~4.30 GB provider pools | ~43–60s cold load; ~2.5 tok/s decode compute-only |
| Grouped quality, explicit strict/F3-style cold | **~0.23 tok/s first request** | 671 MB skeleton before request; packed retention grows after sweep | ~8.5s load + ~8.7s first two-token request |
| Grouped quality, warmed short request | **~1.36 tok/s** | 671 MB `z` + 3.77 GB packed + 527 MB prepared | Actual engine path after load/warm |
| Historical native rwkv.cpp grouped-U8 g64, packed-only | **~2.62 tok/s** | Shape-only GGML matrices + 3.32 GB packed upload | Warm post-upload decode at 4 threads; the g32 quality run did not measure throughput |
| Native rwkv.cpp F1-F5 acceptance matrix | **1.85-2.25 tok/s** | F1-F4 provider-owned bytes 3-462 MB; mmap payload reported separately | 2.9B, 8 generated tokens x 2 samples, explicit 12 GB RSS / 1 GiB provider / 512 MiB native budgets |
| Resident vs grouped streaming, 16 greedy tokens | **exact token match** | Same checkpoint/pack | Pack-streaming parity certificate passed |
| Actual `InferenceEngine` resident vs streaming, 8 tokens | **exact token match** | Same 2.9B checkpoint/pack | `tests/test_real_model_streaming.py` passed |

The native grouped-U8 GEMV now reuses per-input group sums for aligned matrices
and assigns contiguous output rows to each worker. This is a source and DLL
optimization only. The rates above predate it, and no benchmark or parity run
has been repeated for this change.

### Current rwkv.cpp F-tier gate status

The acceptance harness reports cold and warm rows separately and now enforces
the requested ratios and memory domains. The current raw 0.1B native run
(64 generated tokens x 5 samples, `RWKV_CPU_THREADS=1`) measured:

| Tier | Cold tok/s | Warm tok/s | Warm/F5 | Gate |
|---|---:|---:|---:|---|
| F1 | 51.26 | 50.98 | 0.961x | pass |
| F2 | 53.31 | 52.13 | 0.982x | pass |
| F3 | 52.63 | 49.69 | 0.936x | pass |
| F4 | 50.06 | 50.46 | 0.951x | pass |
| F5 | 54.15 | 53.07 | 1.000x | reference |

The larger real 2.9B grouped-U8 run is diagnostic beyond the pack's
short-smoke certificate (long-run quality remains open), but it passes the
native throughput and memory acceptance gates. With 8 generated tokens x 2 samples,
12 GB RSS, a 1 GiB provider budget, and a 512 MiB native-layer budget it
measured:

| Tier | Cold tok/s | Warm tok/s | Cold/F5 | Warm/F5 | Provider-owned MB | Mmap MB | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| F1 | 2.02 | 1.90 | 0.992x | 1.026x | 2.9 | 2,937 | pass |
| F2 | 2.02 | 1.99 | 0.994x | 1.075x | 0.4 | 367 | pass |
| F3 | 2.24 | 1.90 | 1.100x | 1.026x | 370.1 | 2,570 | pass |
| F4 | 2.25 | 2.12 | 1.105x | 1.146x | 461.9 | 2,478 | pass |
| F5 | 2.03 | 1.85 | 1.000x | 1.000x | 188.7 | 0 | reference |

`provider_cache_bytes` is process-owned provider memory. Stable mmap-backed
packed records are not charged as a second heap copy; they are reported as
`provider_mmap_bytes`, while `provider_layer_cache_bytes` and
`provider_resident_bytes` expose the two owned subdomains. This fixes the
previous double-counting of resident native views and keeps the explicit
provider cap auditable. F5 is a high-RAM reference and is not expected to fit
the 12 GB F-tier RSS envelope on this 2.9B host.

Earlier all-LUT2 runs measured approximately `0.40 / 0.39 tok/s` for F1/F3.
The spread is expected on these very short CPU runs.

## Capability matrix

| Area | Status | Evidence / entry point |
|---|---|---|
| CPU synthetic streaming | Supported | `tests/`, `bench/bench_generate.py` |
| CPU ChatRWKV resident | Supported reference path | `bench/bench_f1_f3.py --backend chatrwkv --tiers F6` |
| CPU ChatRWKV BF16 streaming | Supported, quality baseline | operator-prepared RWKV pack + checkpoint |
| CPU legacy LUT2 F1/F3 | Removed; superseded by grouped-U8 and failed quality gates | historical benchmark results only |
| CPU native-safe grouped-U8 direct GEMV | Promoted compact direction; exact pack certificate and bounded native F1-F4 throughput/memory gates required, while long-run quality remains open | `rwkv_ssd/native/lut2_gather.c`, `docs/MODEL_IMPORT.md` |
| CPU grouped-U8 decode | Broadcasted complete-group decode avoids per-element group-index allocation; measured 5.05x faster in the current 4.2M-element microbench | `rwkv_ssd/runtime/pack_codec.py`, `bench/bench_cpu_optimizations.py` |
| CPU whole-pack zstd cold storage | Optional and quality-neutral; logical offsets verified and transparent through mmap/pread/threaded stores; hot-read overhead keeps it opt-in | `rwkv_ssd/tools/pack_runtime.py`, `rwkv_ssd/runtime/io_zstd.py` |
| CPU recurrent-state publication | Uncontrolled decode publishes only the final state/logits; controlled decode preserves resumable pre-token snapshots | `rwkv_ssd/backends/rwkv7_forward.py`, `rwkv_ssd/backends/rwkvcpp.py` |
| rwkv.cpp packed vocabulary head | Implemented as an explicit memory-saving option; rejected as the default speed path after packed GEMV measured slower than dense BLAS | `RWKVCPP_NATIVE_LAYER_PACKED_HEAD=1`, `rwkv_ssd/backends/rwkvcpp.py` |
| CPU DeepEmbed sidecar lookup | Direct mmap row reads avoid full vocabulary-table copies; measured approximately 19–1,202x faster across scattered, contiguous, and single-row probes on a 64 MiB table | `rwkv_ssd/runtime/deepembed.py`, `bench/bench_cpu_optimizations.py` |
| CPU qkv/DEA batch prefill/decode | Optimized reference-only shared-layer prompt prefill and decode with exact state/logit parity; current two-session probe is 1.17x with 50% fewer layer loads, while focused multi-layer probes reached 1.28–1.75x | `rwkv_ssd/runtime/deepembed.py`, `tests/test_deepembed.py` |
| CPU rwkv.cpp shared-sweep batch prefill/decode | Native layer-outer/session-inner prefill and decode with exact 0.1B two-session greedy parity; 2.67–3.27 aggregate tok/s versus 1.34–1.60 independently; repeatable A/B runner added | `rwkv_ssd/backends/rwkvcpp.py`, `rwkv_ssd/runtime/engine.py`, `bench/bench_rwkvcpp_weight_stationary.py` |
| rwkv.cpp native grouped-U8 | Packed-only CPU graph; ~2.62 tok/s warm at four threads, with native ABI and malformed-record checks | `backends/rwkvcpp_ref/rwkv_native_u8.inc`, `docs/BACKENDS.md` |
| rwkv.cpp native GGML | Supported CPU backend; ~2.8 tok/s FP16, ~3.5 tok/s Q5_1, and ~4.2–4.6 tok/s Q4_K best observed on 2.9B | `docs/BACKENDS.md`, `tests/test_rwkvcpp_backend.py` |
| ChatRWKV/rwkv.cpp four-way parity | Exact greedy token/text match on checked-in 0.1B prompts; configurable logit/state guardrails pass | `bench/bench_backend_conformance.py`, `tests/test_parity_conformance.py` |
| Archived non-RWKV adapters | Retained as research fixtures only; excluded from the maintained engine, CLI, HTTP, and F-tier product contract | `rwkv_ssd/backends/sequence.py`, archived backend modules |
| HTTP process workers | Bounded spawned pool, session routing/state envelopes, cancellation/restart/metrics contract covered by synthetic integration tests | `app/worker_pool.py`, `tests/test_worker_pool.py`, `tests/test_serve.py` |
| Intel XPU | Experimental RWKV-7 dense BF16 compute and pack path; not release-qualified | Intel Arc 140V, `torch 2.13.0+xpu`; see below |
| NVIDIA CUDA / Albatross | Experimental built-in `faster3a_2607` pack adapter. 0.1B L4 token parity and short throughput profile passed; larger-than-VRAM run pending | [Backend setup](BACKENDS.md#nvidia-albatross), [benchmark procedure](../bench/README.md#profile-albatross-cuda-streaming) |
| GPUDirect Storage | Research. The current Albatross provider path stages through host memory | [SSD streaming frontier](SSD_STREAMING_FRONTIER.md#linuxnvidia-only-validation) |
| rwkv.cpp | Supported CPU backend; grouped-U8 native path is CPU-only and quality-qualified per pack | `docs/BACKENDS.md` |

## NVIDIA Albatross status

The engine uses the upstream `faster3a_2607` kernels to run ordinary RWKV-7 on
CUDA with per-block weights supplied through the pack provider. The Colab
workflow starts with CUDA generation and checks pack reads and finite logits.
It then profiles warm and cold starts on the selected checkpoint.

On 28 November, all 17 focused tests passed. A CPU run on Linux confirmed
that advisory eviction could produce backing-storage reads while preserving
greedy IDs. The default Python suite reported 603 passed and 12 skipped, with
two pre-existing failures in the CLI prompt-file smoke and the mixed-codec
layer fixture. The first Colab L4 attempt reached extension compilation and
hit an internal NVCC 13.0.88 assertion. The notebook now retries that compiler
failure with CUDA 13.1.2. All four CUDA translation units for the Albatross
extensions compiled locally with the retry compiler for the L4 target.

The 0.1B L4 run then passed the streaming smoke, warm/cold profiler passes,
HTTP trace, and the same-checkpoint upstream resident comparison. Warm and
cold streamed decode measured 10.53 and 9.95 tokens/s. The resident reference
measured 152.32 decode tokens/s. Both modes generated the same four token IDs
and the same final top-five token ranks. The cold request read 184.8 MiB from
backing storage, and provider telemetry recorded 906.99 MiB of logical layer
reads across prompt prefill and four decode tokens. The model is much smaller
than L4 VRAM, so these numbers establish execution and parity, but don't
measure a genuinely over-VRAM model. The Colab notebook now supports a pinned
13.3B checkpoint whose 26.54 GB weight file exceeds L4 memory. [Run the
13.3B streaming diagnostic](BACKENDS.md#albatross-colab-diagnostics).

## XPU status

The local `.venv-xpu` environment now executes RWKV-7 matrices on the Arc GPU.
The verified runtime is:

- Intel Arc 140V GPU, 16 GB shared/system-visible memory
- Python 3.12.13
- `torch 2.13.0+xpu`
- `torch.xpu.is_available() == True`, one device detected
- synchronized BF16, FP16 and FP32 matrix probes pass
- a resident RWKV-7 2.9B BF16 inference smoke passed with exact greedy token
  equality against the CPU ChatRWKV run

XPU compute uses the ChatRWKV pack-built skeleton and ordinary Torch forward
operations. `rwkvcpp` remains the CPU/native backend. DeepEmbed qkv/DEA and
grouped-U8 XPU execution are not supported. The Arc path is still experimental:
one short resident-mode comparison is not a quality, thermal, or
SSD-streaming release gate. Resident mode loads weights from the pack into
shared system memory before decode; it does not demonstrate per-token disk
reads.

### Arc 140V resident smoke

This diagnostic used the same 2.9B RWKV-7 checkpoint, prompt, 16 greedy
tokens and BF16 ChatRWKV path on CPU and XPU. After one warm-up request, two
measured requests had matching token IDs:

| Device | Load time | Median decode rate | Median request rate | Process RSS |
|---|---:|---:|---:|---:|
| CPU, resident checkpoint | 29.01 s | 3.06 tok/s | 2.82 tok/s | 11.41 GiB |
| Arc 140V, resident pack | 27.12 s | 10.45 tok/s | 9.75 tok/s | 8.23 GiB |

This is a small one-host diagnostic, not a release benchmark. The complete
record and pack hashes are in
[`bench/results/xpu_arc140v_rwkv7_20261126.json`](../bench/results/xpu_arc140v_rwkv7_20261126.json).
Separate strict Arc streaming on the same pack stayed near 0.29 decode tok/s
after removing redundant host copies. It read about 5.23 GB of logical weight
payload per sweep, with no provider layer cache. See the
[streaming diagnostic](../bench/results/xpu_arc140v_rwkv7_streaming_20261126.json)
for the before/after and page cache limits.

The earlier July XPU numbers below are a separate CPU-compute plus XPU-LUT2
decode experiment; they are not XPU model-compute measurements.

### Historical CPU-compute/XPU-decode measurements

These single-sample results used `RWKV_TRINITY_XPU_AUTO=1`,
`RWKV_TRINITY_XPU_MIN_NUMEL=1`, `mmap`, and CPU `bf16` model computation. F6
is a resident CPU reference. They are retained as historical decode-placement
evidence, not as the current Arc compute result. Full JSON evidence is in
[`bench/results/xpu_chatrwkv_lut2_20260721.json`](../bench/results/xpu_chatrwkv_lut2_20260721.json).

| Model / pack | F6 resident | F1 strict | F3 hot3 |
|---|---:|---:|---:|
| 0.1B LUT2 | 20.14 tok/s | 10.26 tok/s | 13.63 tok/s |
| 2.9B all-LUT2 | 2.79 tok/s | 0.54 tok/s | 0.69 tok/s |

## Production entry points

| Need | Use |
|---|---|
| Run the application | `python -m app.cli --help` |
| CPU/RWKV real-model throughput | `bench/bench_f1_f3.py` or `bench/bench_throughput.py` |
| Experimental NVIDIA CUDA stream profiling | [Albatross Colab and Linux commands](../bench/README.md#profile-albatross-cuda-streaming) |
| RAM/F-tier frontier | `bench/bench_io_ceiling.py` |
| Streaming/storage matrix | `bench/bench_streaming_matrix.py` |
| Synthetic regression | `bench/bench_generate.py` |
| Pack validation | `python -m rwkv_ssd.tools.verify_pack <pack>` |
| Full test suite | `python -m pytest tests/ -q` |

See [`../bench/README.md`](../bench/README.md) for the benchmark catalog and
reporting rules. See [`README.md`](README.md) for the documentation map.

## Work queue

1. Measure sustained Arc decode, prompt prefill and large-model SSD-streaming
   separately; repeat parity and quality checks after the device route.
2. Continue reducing the CPU grouped-U8 GEMV/state-update floor and profile
   the vocabulary head separately; native rwkv.cpp is ~2.62 tok/s warm at its
   best measured thread count and still far from 15 tok/s.
3. Run the NVIDIA CUDA smoke and verify warm/cold throughput, kernel/copy
   traces, and output parity with the same resident checkpoint.
4. Treat the old all-LUT2 2.9B pack as an archived reproduction artifact; new
   native-safe packs should use the grouped-U8 matrix policy.
5. Move only clearly stale scripts/results into `archive/` after references
   are audited; organization should not silently delete research history.
