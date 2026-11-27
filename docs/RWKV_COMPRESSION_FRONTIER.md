# Compression and on-demand expansion for RWKV

The useful target is **fewer bytes per recurrent sweep at a fixed quality
and memory budget**. A small checkpoint only helps throughput when the
time saved reading and moving its weights exceeds the cost of preparing them.
Weight-only methods below apply to the engine's streamed matrices; KV cache
compression and mixture-of-experts results do not address this bottleneck.

## What the papers add

| Paper | Why it is relevant here | Main limit |
|---|---|---|
| [RWKVQuant](https://arxiv.org/html/2505.03803), Table 2 | Strongest model-family baseline. Hybrid scalar/vector PTQ at **3.275 BPW** achieved 52.40% mean zero-shot accuracy vs 55.08% BF16 on RWKV-7 1.47B; LAMBADA PPL was 5.24 vs 4.80. It routes quantization by distribution and outliers and explicitly addresses RWKV's elementwise mixing. | Above 1 bit; these are the paper's RWKV checkpoints, not the laptop's 2.9B checkpoint or an Arc validation. |
| [HBLLM](https://arxiv.org/html/2512.00862v3), §§3–4 | Strong standalone near-binary PTQ experiment to try after the RWKV baseline. It reports 6.71 perplexity at 1.08 average weight bits on LLaMA-2 13B. Local Haar pairs, saliency, and separate frequency scales suit a tile decoder or a local activation transform. | Count scales, positions and exceptions. The paper's latency section estimates inference cost; actual Arc throughput and RWKV fidelity need measurement. |
| [LittleBit-2](https://arxiv.org/html/2603.00042v2), §§4.3–4.4 and Table 2 | Rotates both latent factors during initialization and aligns them to binary vertices using an orthogonal fit. It keeps LittleBit's format and needs no runtime activation rotation. On Gemma-3 27B at 0.1 reported body bits, WikiText-2 PPL improved from 17.72 to 16.38. | The paper's quality results include training. At 0.1 reported body bits the total is dominated by uncompressed globals; those numbers cannot be applied to RWKV. |
| [ShamAN-Q](https://arxiv.org/html/2609.38521v1), §§4–5 | Direct PTQ extension to NanoQuant. Changes reconstruction geometry on both input and output and reallocates binary ranks at the same storage budget. At around 1 BPW on Qwen3-Base 0.6B it reports WikiText-2 PPL 22.96 vs NanoQuant's published 27.56. | Full curvature and calibration are expensive. Try the rank-allocation principle before porting the full solver; Qwen results do not establish RWKV quality. |
| [MatGPTQ](https://arxiv.org/html/2602.03537v2), §§3–4 | Best match for reading different precisions from **one** file: separate bit-plane buffers for 2/3/4/6/8-bit inference. A layer can have a cheap base and optional correction bytes without duplicate complete packs. | Above 1 bit. Optimized kernels are CUDA. Nested fitting and plane-aware offsets matter: truncating arbitrary indices or coalescing across the skipped planes does not reproduce it. |
| [UltraSketchLLM](https://arxiv.org/html/2506.17255v2), §3 | Research candidate around 0.5 BPW; a sketch plus matrix formulation is closer to compute-for-storage than an irregular sparse gather. | Uses fine-tuning. The hardware results and cost do not transfer to the current Arc stack. |
| [BiLLM](https://arxiv.org/abs/2402.04291) and [ARB-LLM](https://arxiv.org/abs/2410.03129) | Useful near-binary controls for keeping high-saliency columns and refining binary scales without training an entire model. | Metadata and small-model quality can dominate. [STBLLM](https://arxiv.org/abs/2408.01803) additionally depends on structured sparsity; its cited NVIDIA sparse acceleration is not an Arc baseline. |
| [ZipNN](https://arxiv.org/html/2411.05239v2) and [NeuZip](https://arxiv.org/html/2410.20650) | Same broad idea as lossless weight expansion: entropy-code the predictable BF16 fields and reconstruct just in time. Useful for exact weights or for re-compressing an already quantized payload. | Lossless BF16 does not generally approach one bit. Size ratios and GPU throughput from the papers are not local readings. |

These papers use different models, corpora, metrics and conventions for hand-
selected high-precision tensors. Compare candidates on the same checkpoint
and record actual bytes including scales, headers, alignment and preserved
weights. The first near-binary quality ladder should compare HBLLM-style
local groups and LittleBit-2/ShamAN-Q-style factors against an RWKVQuant-style
3–4-bit control on the same FFNs and held-out continuations. Measure recurrent
state drift as well as token likelihood.

### A local LittleBit-2 initialization check

The [aligned fit](../bench/results/rwkv7_littlebit2_alignment_arc_20261126.json)
applied eight orthogonal alignment steps to the existing LittleBit-style
initialization on the key and value projections of RWKV-7 0.1B block 5. At the
same **0.575 BPW** for the selected projections, relative weight error fell
from 0.828/0.828 in the [unaligned fit](../bench/results/rwkv7_littlebit_arc_control_20261126.json)
to 0.795/0.793. Mean next-token KL against dense was essentially unchanged
(0.870 to 0.868 across four held-out prompts). Both fits matched the dense
top prediction on one prompt and changed the generated sequence. This is an
initialization probe without training; it did not pass the local quality check.

```powershell
& .\.venv-xpu\Scripts\python.exe bench\bench_littlebit_ffn.py `
  --pack .\arc_xpu_0.1b.pack --device xpu --block 5 --rank 192 `
  --residual-rank 128 --factor-dtype bf16 --max-tokens 3 --trials 2 --alignment-steps 8 `
  --quality-prompt 'The capital of Canada is' --quality-prompt 'def factorial(n):' `
  --quality-prompt 'A story begins with' --report tmp\littlebit2-alignment.json
```

## Measure the compute-for-storage trade-off

The existing whole-pack zstd store expands once into host RAM, so it is an
archive/load option. The existing Trinity LUT2 decoder is closer to online
SSD streaming: it expands a layer on CPU or GPU. The local warm profiles
served most requested bytes from the OS cache; latency on that path and on
the physical drive are separate problems.

`bench/bench_weight_expand.py` reads one matrix from an existing pack and
builds both temporary representations in RAM. It measures synchronized
preparation after loading the bytes, including the accelerator transfer and
final layout when applicable. It records a serial crossover in decimal GB/s
using `bytes saved / extra prepare time`. It does not flush caches, time
physical reads, or measure end-to-end throughput. Double buffering can cover
some of the preparation time; on Arc both stages still compete for shared RAM.

```powershell
$python = '.\.venv-xpu\Scripts\python.exe'
& $python bench\bench_weight_expand.py --pack .\arc_xpu_2.9b_bf16.pack `
  --device xpu --samples 7 --report tmp\expand-arc.json
& $python bench\bench_weight_expand.py --pack .\arc_xpu_2.9b_bf16.pack `
  --device cpu --samples 7 --report tmp\expand-cpu.json
```

One [Arc run](../bench/results/rwkv7_expand_arc_byte_table_safe_20261126.json)
compared the same 10,240 × 2,560 real FFN matrix over seven samples per path:

| Path to final Arc layout | Input size | Median preparation |
|---|---:|---:|
| Raw BF16 | 52.43 MB | 6.34 ms |
| Lossless CPU zlib over shuffled byte planes | 37.73 MB | 195.29 ms |
| LUT2 decoded on CPU, then uploaded | 6.55 MB | 38.21 ms |
| LUT2 decoded with legacy Arc gather | 6.55 MB | 41.74 ms |
| LUT2 decoded with Arc byte lookup | 6.55 MB | 7.70 ms |

The lossless path returned the original bytes. Both Arc LUT2 decoders
matched the CPU LUT2 decoder exactly. LUT2 itself was lossy, with 35.4%
relative weight error on this matrix. A [CPU-only run](../bench/results/rwkv7_expand_cpu_20261126.json)
measured 36.20 ms for LUT2 preparation and a serial crossover of about
1.27 GB/s versus an already-loaded raw buffer. This baseline uses a CPU
transpose view. The zlib probe is a control, not an implementation of ZipNN
or NeuZip. The legacy gather only breaks even below about 1.30 GB/s in this
serial model. The byte lookup saves 45.88 MB at an extra 1.36 ms of
preparation, widening the range in which paying for expansion makes sense.
These estimates need a serial or pipelined run that actually reads the SSD.

### Trinity, NanoQuant and other low-bit readings

On the 0.1B block-5 quality
screen, plain global-codebook LUT2 reached mean KL **0.276** at 2.0 BPW,
grouped LUT2 reached **0.094** at 2.25 BPW, and Hadamard LUT2 reached
**0.065** at 2.67 BPW. The same screen's NanoQuant candidates reached 0.256
at 0.67 BPW and 0.152 at 1.0 BPW. These use different storage budgets.

Grouped and Hadamard Trinity also had lower recurrent state error than plain
LUT2 in this block. In a separate Arc projection probe, the byte-table path
expanded a 2-BPW payload in about the time of raw BF16 staging.

The 2.9B RAM spot-check was intentionally small: one FFN pair, three
prefix/prompt probes, and 12-step NanoQuant/ShamAN fits. No pack or factor
file was written. On this larger model the local results were much closer to
dense: plain LUT2 KL **0.005**, grouped LUT2 **0.0045**, HBLLM-style **0.0094**,
NanoQuant 0.35 **0.0155**, 0.45 **0.0144**, 0.55 **0.0148**, and 0.67
**0.0125**. NanoQuant 0.45 matched the dense top token on all three probes;
the other reported low-bit fits did too. A separate 0.55 LittleBit
initialization fit scored KL **0.0113**, state error **0.0719**; NanoQuant
0.55 scored KL **0.0148**, state error **0.0722**. ShamAN-style curvature
at 0.55 scored KL **0.0125**, state error **0.0747**. These differences are
small compared with the uncertainty from three probes. The block-aligned
LittleBit-2 path skipped because its current solver caps rank at 384. BTC's
local helper caps matrices at 4 million weights, so it did not run on this
pair. These figures cover a single FFN pair and do not establish full-model
quality.

The larger-model reports are
[`rwkv7_codec_frontier_29b_20261126.json`](../bench/results/rwkv7_codec_frontier_29b_20261126.json),
[`rwkv7_codec_frontier_29b_low_20261126.json`](../bench/results/rwkv7_codec_frontier_29b_low_20261126.json),
[`rwkv7_codec_frontier_29b_045_20261126.json`](../bench/results/rwkv7_codec_frontier_29b_045_20261126.json),
and the [RAM-only classic-method spot check](../bench/results/rwkv7_codec_frontier_29b_classics_20261126.json).

### 2.9B ShamAN-style and NanoQuant pair probe

The [block-16 report](../bench/results/rwkv7_codec_frontier_29b_block16_shaman055_nano080_20261126.json)
records one RAM-only fit at each of the requested operating points: ShamAN-style
at 0.55 BPW and NanoQuant at 0.8 BPW. Each fit replaces the same key/value FFN
pair in the existing 2.9B pack. BPW and payload values below are per matrix;
the report records all three prompts, so the KL values remain available
individually as well as in their mean.

| Method | Actual BPW | Rank | Packed bytes per matrix | Resident bytes per matrix | Fit time | Mean KL | Top-token matches | Relative weight error (key/value) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ShamAN-style curvature | 0.5498 | 1,110 | 1,801,600 | 28,416,000 | 20.96 s | 0.02781 | 3/3 | 0.8103 / 0.8217 |
| NanoQuant LB-ADMM | 0.7998 | 1,622 | 2,620,800 | 41,523,200 | 24.89 s | 0.03204 | 3/3 | 0.7447 / 0.7591 |

On the two short prompts and one 24-token history continuation, the ShamAN
KL values were 0.03179, 0.00890, and 0.04276; the NanoQuant values were
0.05023, 0.00734, and 0.03855. Both methods matched all three dense top-token
predictions. On the history probe, candidate next-token NLL was 0.1246 for
ShamAN-style and 0.0874 for NanoQuant, against dense NLL 0.1504; downstream
state error was 0.0976 and 0.1021, respectively. These are distinct bit
budgets and a single FFN pair, so the readings are recorded separately rather
than treated as a matched-budget or full-model comparison. The candidate
factors existed in RAM only; no compressed pack or sidecar was written.

### Block-16 matched-budget RWKV calibration and rank allocation

The [RAM-only ablation](../bench/results/rwkv7_codec_frontier_29b_rwkv_alloc_ab_20261126.json)
compares NanoQuant with ShamAN-style curvature at a matched **0.55 BPW**,
then compares plain NanoQuant with a Jacobian-sensitivity rank split at a
matched **0.67 BPW**. Each row modifies the same FFN key/value pair and uses
12 fitting steps, three calibration texts and three probes (two short prompts
and a 24-token history continuation).

| Method | Key / value BPW | Key / value ranks | Pair fit time | Mean KL | Top-token matches | History next-token NLL | Downstream-state error |
|---|---:|---:|---:|---:|---:|---:|---:|
| NanoQuant | 0.5498 / 0.5498 | 1,110 / 1,110 | 33.48 s | 0.03553 | 3/3 | 0.09414 | 0.10781 |
| ShamAN-style curvature | 0.5498 / 0.5498 | 1,110 / 1,110 | 42.67 s | 0.02767 | 3/3 | 0.12463 | 0.09757 |
| NanoQuant | 0.6699 / 0.6699 | 1,356 / 1,356 | 47.83 s | 0.02699 | 3/3 | 0.10773 | 0.10027 |
| ShamAN-style, sensitivity rank split | 0.5903 / 0.7495 | 1,193 / 1,519 | 86.95 s | 0.02151 | 3/3 | 0.12680 | 0.09610 |

At 0.55 BPW, curvature weighting reduced mean KL and state error while
NanoQuant had lower next-token NLL on the history probe. At 0.67 BPW, the
rank split reduced mean KL and state error against plain NanoQuant, while
plain NanoQuant again had lower history NLL. The split moves bits toward the
key projection, which had the larger sampled Jacobian sensitivity. The
current probes therefore show a metric trade-off, not an overall winner.
The allocation fit took about 1.8 times as long as the equal-budget
NanoQuant fit, and the evidence is still one layer pair. No packed files were
written.

### Solver ablations: diagonal ShamAN and binary-scale iterations

The [diagonal-curvature and iteration reports](../bench/results/rwkv7_codec_shaman_diag_ab_29b_20261126.json)
and [four-iteration probe](../bench/results/rwkv7_codec_power4_ab_29b_20261126.json)
exercise changes to the existing fitters on the same block-16 pair. The
diagonal ShamAN variant folds sampled output-Jacobian sensitivity into
NanoQuant's row scales and avoids the repeated low-rank Sylvester solve. It
fit faster in these runs, but its mean KL/state error did not improve: at
0.55 BPW it scored 0.03537 / 0.11149, versus 0.02716 / 0.09718 for the
full-curvature fit. At 0.67 BPW it scored 0.03485 / 0.10761, versus
0.02925 / 0.09045. This remains an optional benchmark ablation, not the
ShamAN path used for other reports.

NanoQuant's sign projection now exposes its positive-power iteration count
without changing the default of 12. At 0.55 BPW, a four-iteration fit scored
mean KL 0.03043 and state error 0.10270, compared with 0.03530 and 0.10781
for the 12-iteration run; history NLL moved the other way, 0.11129 versus
0.09414. At 0.8 BPW, four iterations scored mean KL 0.02995 and state error
0.09737, compared with 0.03204 and 0.10214 for the earlier 12-iteration
probe, while history NLL rose from 0.08739 to 0.14136. All probes matched
3/3 dense top tokens. These are only three probes, and pair-fit times varied
widely between runs, so the new iteration option is for controlled research;
the default remains 12 and no quality winner is selected.

For calibration with fewer samples than features, `CurvatureSketch` now
forms the small sample Gram matrix and recovers its right basis instead of
running the rectangular SVD. The solver interface and factor payload stay
the same. This is an exact low-rank construction up to floating-point
rounding; it changes neither the RWKV pack nor the fitted BPW. Future timing
comparisons should isolate sketch-build time from the ADMM iterations.

An [8-iteration cross-codec sweep](../bench/results/rwkv7_codec_power8_cross_ab_29b_20261126.json)
and [rank-allocation run](../bench/results/rwkv7_codec_shaman_alloc_power8_29b_20261126.json)
did not reveal one setting that wins every metric. At 12 ADMM steps, NanoQuant
0.55 and 0.8 scored mean KL / history NLL / state error of
0.03379 / 0.13206 / 0.10713 and 0.03166 / 0.12775 / 0.09835. ShamAN 0.55
scored 0.03188 / 0.13128 / 0.10008; ShamAN 0.67 scored
0.02802 / 0.09543 / 0.09667. Sensitivity-allocated ShamAN 0.67 improved
mean KL to 0.02564 and state error to 0.09343, while history NLL rose to
0.16331. All matched dense top tokens on 3/3 probes.

The [8-step, 8-iteration check](../bench/results/rwkv7_codec_steps8_power8_29b_20261126.json)
cut measured fit time to 13.0 s for NanoQuant 0.8 and 17.1 s for ShamAN 0.67,
but mean KL/state error rose to 0.03961 / 0.11211 and 0.03963 / 0.10768.
History NLL improved to 0.09103 and 0.09711. These remain short, single-pair
probes, and fit times across separate runs are not stable enough to establish
a speedup. Keep both original methods available; the ablations do not justify
a third production codec or changing their default solver settings.

### RWKV-specific options to try in RAM

1. Keep the existing binary factor format. Calibrate on representative RWKV
   histories, so rank and the remaining byte budget are allocated to matrices
   or blocks that most affect held-out logits and recurrent state. Try block
   diagonal or diagonal input/output curvature to keep ShamAN-style fitting
   manageable. Align candidate ranks to the Arc expansion tile and count
   padding, scales and metadata in the budget.
2. At the same total bytes, compare that allocation with a mixed layer policy
   that can use grouped Trinity for selected blocks. Both codecs can prepare
   the existing per-layer buffer; the engine can reuse its reader and layout
   contract. The two payload types need separate expansion dispatch.
3. A tighter hybrid can use a binary factor base plus a Trinity residual on
   selected tiles. Fit the residual after the base, apply it into the same
   output buffer and measure the extra launch and memory traffic. A prior
   NanoQuant plus LittleBit residual probe had mixed quality at equal bytes;
   there is no observed gain yet from a Trinity residual.

Calibration and rank allocation can reuse the current fitter. A production
hybrid would additionally need a payload format, an efficient Arc expansion
path and held-out multi-layer validation. Benchmark both layer expansion and
complete requests at matched bytes before creating a full pack.

### Deeper packed-path profile

[`profile_packed_projection.py`](../bench/profile_packed_projection.py) adds
stage markers for packed-byte upload, byte-table expansion, grouped expansion,
factor-bit upload, factor expansion, layout, and the final matvec. On the
same 2.9B key projection, the synchronized medians were:

| Path | Payload | Synchronized preparation and matvec |
|---|---:|---:|
| Raw BF16, tiled layout | 52.43 MB | 13.92 ms |
| LUT2, tiled layout | 6.55 MB | 10.83 ms |
| LUT2, borrowed layout view | 6.55 MB | 9.69 ms |
| Grouped LUT2, current expansion | 7.37 MB | 65.06 ms |
| Grouped LUT2, direct int32 expansion | 7.37 MB | 26.55 ms |
| Binary factor bits, CPU expansion | 1.80 MB | 99.84 ms |
| Binary factor bits, Arc expansion | 1.80 MB | 9.28 ms |

All equivalent outputs matched. The grouped int32 path is opt-in with
`RWKV_XPU_GROUPED_LUT2_INT32=1`; the regular global byte table remains
`RWKV_XPU_LUT2_BYTE_TABLE=1`. The profile also records Torch CPU/XPU events,
longest device gaps, host waits, input shapes and engine attribution in the
JSON report. This points to grouped expansion and layout materialization as
the next GPU targets, while factorized formats must expand on Arc rather than
on the CPU if they are to trade compute for SSD bytes.
The paired CPU trace shows the same layout effect: keeping the transposed
CPU result as a view took about **1 ms**, while forcing it contiguous took
about 33 ms. CPU packed-factor expansion took about 73 ms versus 15 ms on
Arc. See the [CPU profile](../bench/results/rwkv7_packed_projection_cpu_v2_20261126.json)
and [Arc profile](../bench/results/rwkv7_packed_projection_arc_final_20261126.json).

The byte lookup uses a 256 × 4 table in the output type and one short index
per packed byte, replacing a full array of 64-bit indices and an expanded
FP32 result. `RWKV_XPU_LUT2_BYTE_TABLE=1` opts in for regular global-codebook
LUT2 on Arc. Adding `RWKV_XPU_LUT2_LAYER_BYTE_TABLE=1` batches small LUTs in a
layer into one table upload and one packed-index upload. In a full 33-tensor
0.1B layer encoded in RAM, the layer batch had exact output parity and reduced
the median decode from **11.99 ms** to **9.57 ms**. Device memcpy events fell
from 66 to 2, and host synchronization events also fell from 66 to 2. Larger
and transformed/grouped tensors use their existing specialized paths. The
layer-table option remains opt-in until it has an end-to-end streaming
quality and latency comparison. It does not accelerate grouped or transformed
codebooks. Layers with more than 256 small tensors are split into bounded
table batches; a 257-tensor Arc check matched the CPU decoder exactly across
both batches.

### More 0.1B blocks change the sub-bit ranking

To check whether block 5 was an outlier, the same methods were fit and scored
on blocks 1, 10 and 11 of the existing 0.1B pack, with the same 12 short
prompts/history probes. The benchmark stored small JSON reports only; it did
not write a compressed pack or factor file. Mean KL by block was:

| Block | NanoQuant 0.35 | 0.45 | 0.55 | 0.67 | 1.0 | ShamAN-style 0.55 | 0.67 | Hadamard LUT2 2.67 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.212 | 0.133 | 0.248 | 0.158 | 0.119 | 0.185 | 0.197 | 0.064 |
| 5 | 0.405 | 0.343 | 0.323 | 0.256 | 0.152 | 0.178 | 0.153 | 0.065 |
| 10 | 0.220 | 0.210 | 0.193 | 0.194 | 0.136 | 0.198 | 0.169 | 0.062 |
| 11 | 0.457 | 0.371 | 0.300 | 0.275 | 0.212 | 0.388 | 0.348 | 0.190 |

State error changes that ranking too. At block 1, NanoQuant 0.55 state error
was 0.161 versus 0.276 for ShamAN-style 0.55, despite better KL for ShamAN.
At block 10, the errors were 0.085 and 0.067. The ShamAN method is a
curvature-sketch adaptation, not the paper's complete solver. These short
probes show strong layer sensitivity; they are not whole-model quality
evidence and do not select one fixed-bit winner. Block 11 is the final block,
so it has no downstream recurrent matrices and the harness correctly omits
that state metric there.

See the [block 1 report](../bench/results/rwkv7_codec_frontier_01b_block1_20261126.json),
the [block 5 frontier](../bench/results/rwkv7_codec_frontier_01b_20261126.json),
the [block 10 report](../bench/results/rwkv7_codec_frontier_01b_block10_20261126.json),
and the [final-block report](../bench/results/rwkv7_codec_frontier_01b_block11_statefix_20261126.json).
The layer decoders now preserve the manifest dtype of each tensor and check
for truncated packed payloads before unpacking. Arc transfers from temporary
CPU buffers wait before those buffers can be reused. The mixed-layer check
matched CPU and Arc on BF16, FP16, and FP32, including grouped, transformed,
and row-padded layouts. Newly encoded FLUTE rows
with widths not divisible by four use the correct boundaries. A blob made
with the old encoder at those widths must be re-encoded from its source if
the old packing lost indices; decoding alone cannot recover them.

### Trinity frames and read-ahead

`bench/bench_trinity_stream.py` compares the original Trinity zlib wrapper
with raw packed LUT2 frames. One temporary file holds the same packed data
in each format. The benchmark removes it at completion and caps it at 64
MiB. It reads FFN pairs with mmap, decodes the same weights, prepares the
matmul layout, and runs one FFN for each pair. The parallel variant owns two
host buffers with at most one read in flight. No model pack is created.

```powershell
& .\.venv-xpu\Scripts\python.exe bench\bench_trinity_stream.py `
  --pack .\arc_xpu_2.9b_bf16.pack --device xpu --blocks 4 5 --samples 5 `
  --report tmp\trinity-stream.json
```

In the [2.9B Arc comparison](../bench/results/rwkv7_trinity_stream_arc_v2_20261126.json),
two RWKV FFN pairs contained 209.72 MB of dense BF16. Raw LUT2 used 26.21 MB;
zlib used 25.16 MB, a further reduction of only **4.0%**. Serial raw frame
reads plus Arc byte lookup and FFN took **43.3 ms**; zlib took **304.0 ms**.
The serial raw frame took **132.2 ms** with CPU expansion and **240.7 ms**
with the older Arc expansion. Final FFN outputs matched exactly across
these variants. On this warm mmap run, one read ahead hid about 1.6 ms of
read wait in the raw Arc byte lookup case but the wall median grew to 57.6
ms. It also doubled the host staging space from 13.1 to 26.2 MB. This is
evidence to keep raw LUT2 first on warm runs and measure cold SSD reads
before choosing when to prefetch. It cannot establish generation speed.

### Partial residency on Arc

The existing [Arc partial-residency profile](../bench/results/xpu_arc140v_partial_residency_20261126.json)
kept layers 0–10 resident for the 2.9B model. Across three-token requests,
the median decode rate was **0.547 tok/s** versus **0.357 tok/s** in streaming
mode, and decode time fell from **8.15–8.66 s** to **5.27–5.92 s** in the
measured samples. Both modes returned the same token IDs. Partial mode used
about **2.63 GB** for its resident model state and requested **13.07 GB** of
logical layer reads; streaming requested **20.91 GB**. This is a useful
speed/memory trade-off on Arc shared memory, but not a low-RAM default: the
resident allocation is substantial, and first-request timing was noisy. A
next profile should sweep the resident-layer budget and report peak process
and Arc allocations alongside end-to-end generation, rather than relying on
one fixed residency profile.

### Deep Arc copy attribution

The [repeated raw-slab traces](../bench/results/profile_arc_raw_slab_ab_off_20261126.json)
and [single-slab traces](../bench/results/profile_arc_raw_slab_ab_on_20261126.json)
profiled the same 0.1B dense pack with deterministic two-token generation,
four measured requests, and one warmup. IDs matched in both arms. The slab
cut median wall time from **368 ms to 268 ms**, decode from **227 ms to
153 ms**, and host staging time from **100 ms to 45 ms**. Logical provider
reads remained **544 MB**. Deep event attribution found 1,197 to 39 host
event waits and 1,283 to 125 device copy events. It did not remove the 216
per-request layout copies in the captured prefill/decode trace; those remain
a next target. The current automatic Arc path therefore uses the slab only
for streaming layers up to 32 MiB. The 2.9B A/B was noisy and did not show a
reliable whole-request gain, so larger layers remain on the existing staging
path unless `RWKV_ACCELERATOR_RAW_SLAB=1` is explicitly set.

The [allocator-only run](../bench/results/profile_arc_memory_metrics_20261126.json)
measured 203.9 MB allocated before the request and a 264.9 MB peak, about
61.2 MB of additional allocated memory. The [separate slab-use report](../bench/results/profile_arc_slab_applied_20261126.json)
confirms 24 actual slab layer loads when capped layers are excluded.
Reserved allocator memory peaked at
411 MB. Those values are Torch allocator counters on Arc's shared system
memory, not total GPU or system usage.

The profiler now marks the dense slab upload and the internal plain and
byte-table LUT2 decode stages separately. The [verified stage trace](../bench/results/profile_arc_stage_attribution_20261126.json)
records all 24 slab uploads beneath `upload_raw_layer_slab`, alongside 26
event waits for a one-token request. Its deep report attributes driver
waits, host calls, tensor shapes and device copies to those stages, helping
distinguish CPU launch overhead, accelerator transfer, layout conversion and
matrix work. The short trace is a prioritization tool, not sustained
throughput evidence.

The engine now borrows raw layer frames and packed tensor slices rather than
copying them, and the zlib cache keeps one inflated bundle instead of growing
across the whole model. Large 1-D codebook fitting also computes interval
sums over sorted weights, and encoder index assignment uses bounded tiles.
These changes require no pack migration.

## Storage and scheduling design to try next

1. Keep separate, independently readable tiles or layer frames in a single
   pack. Keep compact data through SSD read and device upload; expand into
   the layout the matmul expects, then release it. Start with fixed sizes and
   no persistent decoded cache. Avoid one whole-model compressed frame.
2. Bound staging to two in-flight slots, so the next packed layer can be
   read while the current layer computes. Start with explicit CPU versus Arc
   decode on the same compressed representation. Use a fence before reusing
   either host or device memory. Strip full-device waits once dependencies
   can be tracked safely on the relevant stream.
3. Optimize adjacent layers together only when it reduces stalls. Report OS
   cache warmth, drive bytes, copy and unpack time, GPU idle gaps and peak RAM.
   Compare expansion with direct packed matvec for single-token decode, where
   writing the dense reconstruction can cost as much as reading it.
4. Add independently readable correction planes after the base path works.
   Fit and qualify a fixed precision policy first. Using a different set of
   weights mid-sequence changes recurrent state; a dynamic precision policy
   needs its own long-context quality check.
