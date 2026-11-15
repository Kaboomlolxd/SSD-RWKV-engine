# SSD-RWKV: A systems study of memory-conscious recurrent inference

## Abstract

This report brings together the measured results and failed hypotheses from the SSD-RWKV project. It describes the engine's pack, residency, execution and session-state paths, then separates evidence from scenario calculations and untested designs. The strongest numerical finding is that retaining native normalization controls sharply reduces the next-token-loss penalty of grouped-U8 controls at group size 128. A follow-up on three new evaluation files, including WikiText-2 and Penn Treebank validation splits and Tiny Shakespeare, reproduces the contrast on a 0.1B checkpoint. A shorter selected-window check finds the same direction on a 2.9B checkpoint. The native CPU study also finds that shared layer sweeps reduce total completion time for two and four simultaneous short requests while preserving greedy text. These results do not establish physical-SSD speedup or a quality-qualified compact inference advantage. We retain secondary measurements that clarify local tradeoffs, and report compression, scheduling, resilience and BlockPack as technical proposals where their inputs or mechanisms remain unverified. A focused precision paper presents the numerical finding in detail; it shares the evidence reported here.

## Evidence ledger

The project contains measured numerical interventions, local timing studies,
parameterized calculations and proposals. The table marks their evidence type
so that a scenario result does not read like an observation.

| Question | Evidence used | Unit and scope | Claim supported |
| --- | --- | --- | --- |
| Control precision | Recorded native evaluator outputs and per-target losses | One 0.1B RWKV-7 checkpoint; 390 fixed-trace positions and two sets of eight windows | Normalization preservation reduces the measured group-128 U8 loss penalty in this configuration |
| Precision follow-up | New per-target teacher-forced losses; native dense uploads | 0.1B checkpoint; three new text sources, 12 windows, 256 targets/window; five policies | Tests the original contrast on new files and separately checks a denser group and normalization-only control |
| Larger-checkpoint follow-up | Same evaluator and frozen policy, reduced sample | 2.9B checkpoint; three validation files, two windows/source, 128 targets/window; three policies | Checks whether the same numerical direction appears at a second model scale; selected windows only |
| Fixed-budget LUT metadata | Paired matrix and text evaluations | 72 matrices; three matrices for random-input timing; eight windows per pilot | Residual metadata repairs improve a poor LUT baseline at equal logical bytes |
| Decode reuse | Alternating warm CPU timing | Three matrices; 1, 2, 4, 8, 16 and 32 uses | Promotion is codec- and shape-dependent |
| Shared sessions | Paired batch-generation timing | Original: eight tokens/session. New: 16 tokens/session, unequal prompt lengths, five alternating trials, 1/2/4 sessions | Tests exact greedy text parity and total completion for a short simultaneous CPU workload |
| Exact continuation | Byte/logit/token equality checks | 30 continuation comparisons; checkpoint intervals 1, 4 and 8 | The recorded state path restores exactly on tested trajectories |
| Promotion policy | Replay against an enumerated oracle | 432 policy replays and 24 comparisons per codec in the follow-up | Benefit-per-byte is a heuristic with measurable losses on heterogeneous cases |

The precision studies upload dense reconstructed tensors. The batching study
uses the local page cache. None measures device-level SSD bytes or an integrated
quality-qualified compact run. The historical compression, scheduler,
resilience and BlockPack drafts are summarized in Appendix F because their
headline results are assigned inputs, unimplemented models or invalid
replications.

## Introduction

A recurrent model keeps a state whose size is independent of the consumed context length for a fixed architecture. Its weights can still exceed a device's practical memory budget. Concurrent sessions also multiply state storage, while compressed weights introduce decoding costs and numerical error. These costs belong to different parts of the runtime and should be measured separately.

SSD-RWKV explores those decisions in a single engine. A pack describes how to locate and decode tensors. A provider decides what stays in memory. A backend executes model operations. Session state can be saved and restored independently of the weight store. This separation permits resident, partial-resident and streaming configurations without changing the mathematical model interface.

This report is the project's main paper. The precision study is the only
companion manuscript retained as a possible independent submission, and it
uses the same evidence rather than an independent experiment. Appendices A
through E contain supporting measurements. Appendix F incorporates the useful
technical questions from five earlier drafts and records why they do not
support separate performance claims. We claim no priority for lookup tables,
residual quantization, weight offload, batching, state caching or
benefit-per-byte selection as general ideas.

## Related work

RWKV and RWKV-7 supply the recurrent model family used here [@rwkv,rwkv7]. RWKVQuant studies quantization for RWKV, while Quamba and Quamba2 study selective state-space models [@rwkvquant,quamba,quamba2]. These are direct context for role-dependent numerical sensitivity. Our control experiment isolates one checkpoint through matched native uploads; it does not compare against their complete methods.

Codebooks and sparse corrections have substantial prior work. AQLM studies additive quantization; SpQR and SqueezeLLM combine compressed representations with exceptional values [@aqlm,spqr,squeezellm]. LUT-GEMM studies lookup-based matrix execution [@lutgemm]. Our equal-byte layouts and CPU reuse measurements examine implementation choices within that broader space.

FlexGen and LLM in a flash study model execution across constrained memory and storage [@flexgen,flash]. PagedAttention studies serving memory management, and Marconi addresses prefix caching in hybrid language models [@paged,marconi]. Their settings differ from this CPU recurrent engine, but they preclude treating offload, shared weight use or prefix caching as new in themselves. This report supplies local evidence rather than a systematic prior-art search or a comparative state-of-the-art evaluation.

## System architecture

### Pack and execution path

A model pack contains a manifest and weight payloads. Tensor entries record names, shapes, data types, codec identifiers, offsets, byte lengths, alignment and residency. Metadata binds the pack to its checkpoint and runtime assumptions. Optional fields describe shards, stripes or faster shadow representations. The baseline logical path is

```latex
\begin{center}
\fbox{\small Weight store}\ $\longrightarrow$\
\fbox{\small Provider/cache}\ $\longrightarrow$\
\fbox{\small Staging/codec}\ $\longrightarrow$\
\fbox{\small Backend/state update}
\end{center}
```

The weight store supplies packed records through file-backed or read-based access. The provider serves tensor requests and tracks its owned allocations. Staging either reconstructs a dense tensor or passes a supported packed record to a kernel. The backend updates a session's recurrent state and produces logits. The manifest's physical layout can therefore change independently of the session interface.

Resident mode retains model weights. Partial residency retains selected tensors or layers. Streaming mode loads layer payloads as needed. A fixed recurrent state removes growth with context length for that state; it does not make total model or process memory constant with respect to model size, concurrency or cache capacity.

### Grouped formats and numerical safeguards

Grouped U8 stores an index per element and group extrema. LUT2 stores a two-bit index into four learned values per group. Group size changes both local approximation and metadata cost. FP16 centroids, sparse residual repairs and dense exceptions offer alternative uses of the same metadata budget. The evaluated LUT layouts are described in Appendix A.

Quantization policy distinguishes large projection matrices, recurrent controls, embeddings and the vocabulary head. A compact format can be valid at the byte level while giving poor model quality. The implementation therefore has certificate and smoke-gate paths that bind a pack to checkpoint, tokenizer, prompts, format and native ABI. A passing certificate only supports its recorded checks. It is not a guarantee across prompts, trajectories or downstream tasks.

### Memory accounting and reuse

Packed provider storage, decoded tensors and native backend allocations are distinct. File mappings and the operating system page cache are another domain. Summing a mapped view and its backing payload as separate heap allocations would overstate owned memory. Conversely, reporting a provider cache cap as total process RAM would omit backend and Python allocations.

A packed kernel reduces the need for a dense copy, while retaining a decoded tensor can amortize decoding over later uses. The decision depends on codec, shape, host, expected reuse and available bytes. Appendix B measures a local crossover. Appendix E evaluates a planner that charges the one-time promotion cost before crediting future savings.

### Shared sessions and state storage

For several sessions, a layer-outer, session-inner schedule applies one loaded layer to each session before advancing. It shares weight access while retaining separate recurrent states. The schedule is implemented through the batch generation path. Appendix C compares it with repeated singleton calls through the same API.

State parking serializes enough state and model identity to resume a session. An exact delta DAG stores full checkpoints and content-addressed XOR deltas between states. Checkpoint spacing bounds the number of deltas needed for restoration. The native continuation API also carries a pending token. Correct reproduction must preserve whether that token has already been consumed. Appendix D tests serialization and continuation under this convention.

### Scope of implementation

```latex
\begin{table}[!htbp]
\centering\small
\caption{System scope. Documented paths are distinguished from paths measured in this report.}
\label{tab:scope}
\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}p{0.21\linewidth}>{\raggedright\arraybackslash}p{0.37\linewidth}X@{}}
\toprule
Area & Implementation & Evidence here\\
\midrule
Native CPU backend & RWKV native bridge and grouped formats & Numerical studies on 0.1B and 2.9B; batching and state on 0.1B\\
Reference and synthetic paths & ChatRWKV reference; synthetic infrastructure & Architecture context only\\
Provider and pack management & Resident, partial and streaming modes; cache tiers; manifests & Batch experiment uses the provider; no isolated SSD study\\
Pack variants & Shards, stripes, shadow data, overlays and compressed stores & Source-level mechanisms; no new benchmark\\
Additional policies & Adaptive residency, content-addressed stores, placement, handoff and telemetry & Implemented or exploratory; no joint evaluation\\
Accelerators & CUDA and GDS adapters depend on hardware and backend support & No accelerator result\\
\bottomrule
\end{tabularx}
\end{table}
\FloatBarrier
```

The source map in the artifact guide identifies the relevant modules. A documented mechanism is not evidence that every combination works or that all features improve performance. Historical repository benchmarks remain separate from the measurements below.

## Evaluation design

The original six studies use engine revision `8ded4aa7f491843831dd750d1592cdcb5859aa38` and the 0.1B RWKV-7 checkpoint. The 30 October follow-up uses the working tree at HEAD `97bd13cab7a8b30ec6a497949566b3350d15c042`; the environment record marks the tree as dirty, and the experiment code and input hashes are retained. The host is Windows 11 on an Intel Core Ultra 7 258V. Both rounds use Python 3.14.3, PyTorch 2.13.0+cpu and OMP/MKL/RWKV threads 4/4/1. The original seed is 20261021; the follow-up seed is 20261030. This is one host, not cross-machine validation.

The text pilots use four windows from each public preprocessed WikiText-2 and Penn Treebank test file. Every window resets state, consumes 32 context tokens and scores 128 targets. A pilot contains 1,024 targets. Endpoint starts use `linspace(0,L-161,4,dtype=int)`. Midpoint starts use `floor((i+0.5)*(L-161)/4)`, fixed before reading the follow-up results. Recorded windows contain 161 tokens, of which the first 160 are used. Training overlap is unknown, and no standard whole-corpus perplexity claim follows.

Loss contrasts pair identical windows and target tokens. The original intervals use 5,000 resamples of eight windows; the follow-up resamples its 12 or six selected windows with seed 20261030. These intervals quantify sensitivity within the selected windows and do not establish population uncertainty or equivalence. Numerical experiments encode and reconstruct controls before dense native upload. A native dense round trip must reproduce logits and state exactly before any follow-up candidate is scored. Timing studies use warm local payloads and their own paired protocols. No experiment establishes physical SSD traffic or a joint system speedup.

## Recurrent-control precision

The control inventory has 5,435,136 source elements in normalization, time mixing, decay, adaptation, value mixing and output gating. One-family LUT2 interventions leave every large matrix unchanged. Six fixed prompts, each followed for 64 reference-generated transitions, supply 390 positions per treatment. Normalization has the largest tested mean KL, 12.064, and maximum KL, 24.687. Its 56,832 elements are about 1.05% of the control inventory. Adaptation and output gating also show large deviations. These are family-level observations under one codec.

The text pilot compares grouped U8 policies. All-control group 128 increases mean loss by +0.1628 nats on endpoint windows and +0.1998 on midpoint windows. Preserving normalization at its dense native reference reduces those values to -0.0021 and +0.0034. The midpoint paired contrast is -0.1964 nats, with conditional interval [-0.2856, -0.1050], and lower loss in seven of eight windows. The endpoint contrast is -0.1649, with interval [-0.1996, -0.1305]. Negative contrasts favor dense normalization. The midpoint residual remains positive, so the result is penalty reduction, not reference equivalence.

```latex
\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figures/control_precision.pdf}
\caption{The report and companion paper use the same control evidence. Left: loss changes relative to native FP16. Right: the per-window midpoint effect of preserving normalization at group size 128. Intervals are conditional on the selected windows.}
\end{figure}
\FloatBarrier
```

The 30 October follow-up adds selected windows from three other text sources
and a smaller run on the 2.9B checkpoint. It uses the same native-upload
intervention and is therefore an extension of the numerical result, not a
separate runtime or corpus-quality evaluation.

```latex
\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figures/precision_followup.pdf}
\caption{Follow-up paired loss contrasts for 0.1B and 2.9B checkpoints. Left: dense-normalization group 128 minus all-control U8 group 128. Right: dense-normalization group 128 minus the dense native reference. Error bars resample selected windows and do not represent population confidence.}
\label{fig:precision-followup}
\end{figure}
\FloatBarrier
```

With dense normalization, group 32 gives +0.0019 nats on endpoint windows and -0.0002 on midpoint windows. Its direct contrasts against dense-normalization group 128 have opposite signs and intervals spanning zero. The evidence therefore supports preserving normalization in this configuration; it does not establish a need for finer groups afterward. The endpoint all-U8 group-32 and group-128 dense-normalization treatments were exploratory completions. The midpoint pilot uses the same source files and does not supply an independent-corpus replication.

The companion paper provides the family table, codec details, treatment chronology and precision-specific limitations. Both documents report the same evidence.

### Frozen follow-up on new text

Before candidate evaluation on 30 October, we fixed a protocol that adds the
WikiText-2 and Penn Treebank validation files and Tiny Shakespeare. The first
two are different splits of the earlier sources; Shakespeare adds a different
kind of text but is still one work. Training overlap is unknown. A seeded
start in each of four nonoverlapping source strata selects 12 windows on
0.1B. Each consumes 64 context tokens and scores 256 targets, giving 3,072
targets per policy. Treatment selection follows the earlier pilots, so this
is a planned follow-up rather than a registered confirmation study.

```latex
\begin{table}[!htbp]
\centering\small
\caption{New 0.1B control-precision results on 12 windows. Loss change is relative to the native reference. Control bytes include the actual codec headers and native bytes for preserved targets, before pack alignment. All paths execute dense reconstructed tensors.}
\label{tab:new-small}
\begin{tabular}{@{}lrr@{}}
\toprule
Policy & Loss change, nats/target & Control bytes\\
\midrule
Native & $0$ & 11,222,016\\
All U8, group 128 & $+0.203589$ & 5,776,936\\
U8 group 128, dense norm & $+0.001056$ & 5,943,288\\
Only norm U8, group 128 & $+0.209402$ & 11,055,664\\
U8 group 32, dense norm & $-0.000305$ & 6,951,720\\
\bottomrule
\end{tabular}
\end{table}
\FloatBarrier
```

Dense normalization beats all-control group-128 U8 in all 12 windows. The
paired mean is $-0.202533$ nats per target with conditional 95% bootstrap
interval $[-0.251348,-0.156158]$. The source-specific means are $-0.188449$
for WikiText-2 validation, $-0.205027$ for PTB validation and $-0.214124$ for
Shakespeare. The dense-normalization residual against the native reference is
$+0.001056$, with interval $[-0.001519,0.003579]$. It is small in these
windows; this is not a quality-equivalence test.

The normalization-only intervention raises loss by $+0.209402$ nats while
leaving the other controls native. That result complements the preservation
contrast: normalization quantization alone is sufficient for a large loss
change under this codec on this checkpoint. Its magnitude need not add
linearly to other control errors. Group 32 after preservation changes the
residual only slightly in this follow-up and costs an additional 1,008,432
control bytes. Keeping normalization native at group 128 adds 166,352 bytes
over all-control U8. These are representation bytes, not measured process
memory or a packed runtime saving.

The complete encoded size for target $i$ is
$n_i+8\lceil n_i/g\rceil+h$ bytes, with $h$ the actual format header. We
sum the encoder's returned lengths rather than inferring a complete record
from its one-byte indices. Preserved targets use the native model's actual
tensor byte count. This accounting also catches controls stored at different
native widths.

### Selected-window check on a 2.9B checkpoint

We ran a reduced version of the same protocol on a second checkpoint. Two
seeded windows per source each score 128 targets, for six windows and 768
targets per policy. This is a scale check, not a broad language evaluation.

```latex
\begin{table}[!htbp]
\centering\small
\caption{Selected-window follow-up on the 2.9B checkpoint. Loss change is relative to the dense native reference. The interval resamples six windows.}
\label{tab:new-large}
\begin{tabular}{@{}lrr@{}}
\toprule
Policy & Loss change, nats/target & Control bytes\\
\midrule
Native & $0$ & 194,324,480\\
All U8, group 128 & $+0.974424$ & 101,584,024\\
U8 group 128, dense norm & $+0.004232$ & 103,041,352\\
\bottomrule
\end{tabular}
\end{table}
\FloatBarrier
```

The paired dense-normalization versus all-U8 contrast is $-0.970192$ nats
per target, with conditional interval $[-1.283202,-0.626679]$; dense
normalization wins in all six windows. Its mean residual versus native is
$+0.004232$, with interval $[-0.000963,0.008092]$. That interval includes
zero but does not establish quality equivalence. Source-specific paired means
are $-0.494937$ for WikiText-2 validation, $-1.181801$ for PTB validation and
$-1.233840$ for Shakespeare. The large all-U8 penalty makes precision
allocation worth investigating, but does not qualify this mixed policy as a
compact deployed model.

### What this result establishes

The evidence identifies a useful precision rule for the tested native
conversion and recurrent controls. It does not compare against a reproduced
RWKVQuant implementation, quantify a complete quantized model's quality or
speed, or explain which individual normalization tensor causes the effect.
The policy was developed on one small checkpoint. The second-checkpoint check
strengthens the direction of the result, but six windows and one host do not
turn it into a general quantization method.

## Shared layer sweeps on unequal prompts

The follow-up uses one loaded 0.1B native CPU engine and the same batch API
for both schedules. Singleton requests run sequentially; the shared schedule
submits the same requests together. Prompts have unequal lengths, generated
length is fixed at 16 tokens per session, and each size uses five alternating
paired trials after warm-up. This extends the earlier eight-token experiment
without introducing an arrival process or variable output lengths.

```latex
\begin{table}[!htbp]
\centering\small
\caption{New warm CPU completion results. Ratio is singleton median divided by shared median. Five paired ratios ranged 0.529--1.193, 1.848--2.125 and 3.048--3.651 for one, two and four sessions. Greedy decoded text matched in every pair.}
\label{tab:new-sessions}
\begin{tabular}{@{}rrrrr@{}}
\toprule
Sessions & Singleton, s & Shared, s & Ratio & Provider GiB, single/shared\\
\midrule
1 & 10.550 & 11.527 & 0.915 & 2.902 / 2.902\\
2 & 20.920 & 10.822 & 1.933 & 5.805 / 2.902\\
4 & 39.536 & 11.232 & 3.520 & 11.609 / 2.902\\
\bottomrule
\end{tabular}
\end{table}
\FloatBarrier
```

Two and four sessions complete faster together in every measured pair. The
one-session ratio varies widely even though the logical API is the same;
background scheduling, cache state and thermal variation can affect these
wall-clock observations. The mechanism is shared layer work across active
sessions. The experiment records text equality, not token, state or logit
equality, and gives no fairness or first-token-latency conclusion. Its normal
file-backed payloads and warm page cache also cannot establish device-level
SSD bandwidth savings. The provider reports roughly one model sweep of
logical streamed bytes for shared two- and four-session generation, compared
with two and four sweeps in the sequential calls. This is an engine-layer
counter. The page cache was warm, so these values are not device traffic.

## Supporting results that change design decisions

The remaining measured results are useful because they constrain choices.
Appendix A finds that residual repairs beat a poor equal-byte LUT baseline,
but its remaining loss penalty is too large for a deployment claim. Appendix
B finds a codec- and shape-dependent crossover for retaining decoded weights:
LUT2 first wins at four tested uses, while U8 often has no win through 32.
Appendix D checks exact saved-state continuation, but deeper delta chains
raise restoration cost and save little storage for the tested states.
Appendix E finds that a benefit-per-byte retention heuristic can lose to
highest-stall even with an accurate reuse forecast. These negative outcomes
belong in the main research account because they reject tempting universal
rules.

Repository measurements also show why provider memory must be distinguished
from process memory. The dated 20 October 2.9B F1/F3 diagnostic reports only
2.95/410.92 MB of provider-owned bytes, alongside 3.26/2.86 GB of mapped
payload and approximately 6.03/5.74 GB of process RSS growth at the high-water
mark. Its warm wall rates are 1.079/1.283 tokens/s. That record has eight
generated tokens and one sample, so it is a diagnostic rather than a headline
benchmark. It demonstrates the danger of presenting provider bytes as total
RAM. The mapped file size, native file size and RSS are different quantities
and must not be added as disjoint allocations.

## Synthesis and open questions

The experiments separate three decisions that a single compression ratio cannot answer. A tensor's numerical role affects whether it should be compressed. The layout determines how bytes are spent on indices, local values and corrections. Execution reuse determines whether decoding is worth retaining in RAM. Concurrency and state storage then add independent scheduling costs.

The supporting results expose useful failures. Equal-byte repairs improve a poor LUT baseline but leave a large loss penalty. Decode-once wins after four measured uses for LUT2 on three matrices, while U8 often has no crossover through 32 uses. Shared sweeps improve completion time for simultaneous short requests, without establishing arrival-time fairness. Exact state restoration succeeds on the tested trajectories, but longer delta chains cost more time. A benefit-per-byte heuristic loses some heterogeneous cases even with an accurate reuse forecast.

These observations do not combine into an end-to-end claim. The quality studies use dense uploads, the kernel studies use isolated matrices, and the promotion study uses replay. A joint evaluation would need a quality-qualified compact pack, an equal process-memory budget, physical I/O counters and complete request traces. The new experiments add longer selected text windows, another checkpoint and unequal prompt lengths, while arrival processes, cache pressure, variable output lengths and tail latency remain untested.

The supporting studies are easier to compare when their units stay visible. The
four panels below retain each study's native measure: shared-sweep completion
ratio, exact-state restore time, one packed GEMV relative to a decode-once
and one-use dense GEMV path, and benefit-per-byte outcomes against the
highest-stall heuristic. The figure is a map of
local tradeoffs, not a composite score. Batch sharing improves with more
sessions, while deeper state checkpoints increase restore cost. Decode reuse
depends strongly on codec and shape, and the benefit-per-byte policy loses
heterogeneous LUT2 cases even when its reuse forecast is accurate.

```latex
\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figures/supporting_evidence.pdf}
\caption{Supporting evidence from the recorded SSD-RWKV studies. The panels show shared-layer completion ratio, exact-state restore times, one-use packed GEMV divided by decode plus dense GEMV, and benefit-per-byte promotion outcomes against highest-stall. The oracle is used elsewhere in the promotion study but is not the comparator in this panel. Each panel keeps its native units and sample scope.}
\label{fig:supporting-evidence}
\end{figure}
\FloatBarrier
```

## Reproduction and availability

The engine source is at [the project repository](https://github.com/Kaboomlolxd/SSD-RWKV-engine). The original prepared artifact contains immutable JSON evidence, token-window specifications, hashes and adapted scripts. The new evidence is in `papers/research_2026/evidence/2026-10-30/`, with the frozen `protocol.json`, per-target records and `summary.json`. The runner is `papers/research_2026/experiments/consolidation_study.py`. It writes a new dated tree and never overwrites the original measurements. The 22 October ZIPs remain older release candidates and do not contain this revision; no current DOI or arXiv identifier is claimed.

The artifact's evidence-only analysis recomputes loss means and paired intervals from per-target records. Run it without a checkpoint or native backend:

```text
python analyze_evidence.py
```

Original native reruns use a separate `native/` workspace. The artifact guide gives the old model URLs, hashes, path overrides and per-study commands. The new runner fixes dataset and window identities before scoring, records the current script hash and environment, requires exact dense round-trip parity, and retains every target loss. Dataset files and weights remain local inputs; only their selected window IDs and source hashes are included. Timing and numerical studies run sequentially. The follow-up is a local native rerun and extension, not a clean-machine replication of the old artifact.

This manuscript, its appendices and author-created figures are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Author-created evidence records and derived analysis outputs use the scoped statement in `LICENSE-evidence.txt`. The current engine and research scripts use the separate software license in the repository root LICENSE and NOTICE; third-party inputs retain their original rights.

## Conclusion

SSD-RWKV supplies an implemented CPU path for studying weight storage,
residency and recurrent session state. Its clearest numerical finding is the
cost of quantizing normalization controls with coarse grouped U8. The
follow-up adds new source files, a normalization-only intervention and a
second checkpoint. Shared sweeps also reduce total completion time for the
tested simultaneous requests. The supporting measurements show where LUT
quality, decode retention, delta storage and greedy promotion fall short.
Together these results support concrete design choices within the tested
scope. The remaining systems question is whether a quality-qualified compact
pack improves complete inference under a measured total-memory and physical
storage budget.

<!-- appendices -->

## Fixed-budget LUT metadata

### Question and representation

Can the same logical storage budget be spent more effectively on local values or residual repairs? The study applies three layouts to 72 large block matrices and leaves controls, embeddings and the vocabulary head dense. Each layout gives 244,150,848 logical model bytes. This includes selected encoded tensors and unchanged dense tensors, without claiming a physical file or process-RAM size.

For 128 weights, the two-bit indices occupy 32 bytes. Each layout has another 16 metadata bytes. Four FP32 centroids per group 128 use all 16. Four FP16 centroids per group 64 use two eight-byte tables per 128 weights. The repair layout uses eight centroid bytes, two one-byte repair positions, four FP16 residual bytes and two reserved bytes. Each layout therefore costs three bits per selected weight before headers and padding. A two-bit index is not a two-bit total representation.

### Measurements

A paired random-input test uses three actual matrices and 32 vectors per matrix. The repair layout lowers aggregate weight RMSE by about 12% relative to FP32 group-128 centroids. The model-level comparison is more restrictive:

```latex
\begin{table}[htbp]
\centering\small
\caption{LUT loss changes relative to the native model, nats per target. The three LUT layouts have the same logical byte total. The larger U8 reference is not a matched-byte competitor.}
\begin{tabular}{@{}lrr@{}}
\toprule
Layout & Endpoint windows & Midpoint windows\\
\midrule
FP32 centroids, group 128 & $+7.3653$ & $+7.6823$\\
FP16 centroids, group 64 & $+7.0008$ & Not evaluated\\
FP16 centroids and repairs, group 128 & $+2.9771$ & $+2.8008$\\
U8, group 64, larger reference & $-0.0004$ & $+0.0011$\\
\bottomrule
\end{tabular}
\end{table}
```

Repairs have lower loss than the uncorrected FP32 LUT in all eight windows of each pilot. The midpoint paired difference is -4.8815 nats, with conditional interval [-5.1838, -4.5264]. The remaining +2.8008 nats penalty is large. The larger U8 reference uses about 307.85 MB logical bytes. Its small measured change does not validate LUT quality.

### Boundary and reproduction

This comparison supports a local metadata allocation result, not a usable two-bit model or an improvement over calibrated quantization methods. It needs matched-byte calibrated baselines, independent checkpoints and longer scoring. Use `native/experiments/paired_lut_quality.py`, `native/round2/experiments/quality_research.py corpus` and `native/round3/experiments/replication.py`. Evidence is in `fixed_budget_lut.json`, `corpus_quality.json` and `complementary_replication.json` under the corresponding recorded rounds.

## Packed execution and decode reuse

### Question and protocol

When does one full decode followed by dense matrix-vector products cost less than repeatedly computing from packed records? The initial scan covers 18 combinations of matrix, codec and group size. The follow-up fixes group 128 and uses `blocks.0.att.key.weight`, `blocks.5.ffn.key.weight` and `blocks.11.ffn.value.weight`. Each codec and matrix is measured at 1, 2, 4, 8, 16 and 32 uses.

The paths consume identical input vectors. The retained path includes its decode once per sequence. Each setting has 11 alternating samples and two sequences per sample. Parity checks compare the outputs before timing. Payloads are warm and in memory. Retaining a decoded FP32 matrix adds four bytes per matrix element beyond any packed copy kept by the caller.

### Results and boundary

For LUT2, the first tested reuse count with a lower decode-once median is four on all three matrices. For U8 it is 32 on the attention key matrix; neither feed-forward matrix shows a win through 32 uses. A first tested win is a discrete observation, not an exact continuous break-even point.

These measurements show why a universal decode-and-retain rule is inadequate. They do not measure complete model inference, cold storage, physical SSD bandwidth, eviction pressure or process memory. CPU threading, BLAS, shape and cache warmth can change the result. Run `native/experiments/run_studies.py codecs` and `native/round2/experiments/systems_research.py reuse`. Raw evidence is `codec_execution.json` and `reuse_crossover.json`.

## Shared layer sweeps across sessions

### Question and protocol

Does processing several sessions per loaded layer reduce the total completion time of a fixed simultaneous workload? Both the singleton and shared paths use `generate_batch` on the same loaded engine. The singleton path invokes batches of size one sequentially. The shared path submits the same prompts together. The study measures five alternating paired trials at one, two and four sessions, with eight generated tokens per session.

### Results

```latex
\begin{table}[htbp]
\centering\small
\caption{Warm shared-session evaluation. Ratio is singleton total median divided by shared total median. Five paired trials per row gave paired-ratio ranges 0.913--1.235, 1.557--2.103 and 3.033--3.821 for one, two and four sessions. The equality check covers decoded text.}
\begin{tabular}{@{}rrrr@{}}
\toprule
Sessions & Singleton median, s & Shared median, s & Ratio\\
\midrule
1 & 4.404 & 4.495 & 0.980\\
2 & 8.227 & 4.119 & 1.997\\
4 & 16.493 & 4.658 & 3.541\\
\bottomrule
\end{tabular}
\end{table}
```

Decoded text matches in every recorded paired trial. This timing study does not record sufficient equality evidence to claim token, logit or state identity. Reported logical streamed bytes count provider activity; they are not physical SSD byte measurements. The operating system cache is warm.

The paired-ratio ranges are wide relative to the one-session median, so the
small one-session difference should not be read as a scheduling effect. The
two- and four-session comparisons measure total completion for these
simultaneous requests, with no arrival process or unequal output lengths.

### Boundary and reproduction

The result applies to simultaneous short requests and total workload completion. It does not establish first-token latency, service throughput under arrivals, fairness or production tail behavior. Unequal prompt and output lengths may change the tradeoff. Run `native/round2/experiments/systems_research.py batching`. The artifact identifies the exact dense runtime pack by manifest and payload hashes. Evidence is `same_api_batch.json` and the derived summary.

## Exact state continuation and delta storage

### Representation and protocol

The state store uses content-addressed nodes, full checkpoints and exact XOR deltas. Checkpoint intervals 1, 4 and 8 bound maximum delta depth to 0, 3 and 7. Reconstruction must recover every state byte. Model identity and the native pending-token convention are part of the continuation contract.

The evaluation records 30 continuation comparisons. Checks cover restored state followed by generated tokens, final logits and final-state bytes, including disk-only restoration and fresh-prefix comparisons. For an independent uninterrupted reference, the fresh-prefix experiment saves state before the final prompt token and marks that token as pending. Treating it as already consumed would make the comparison invalid.

### Results and boundary

The recorded continuation comparisons match exactly. Median restoration times are approximately 12.1, 170.3 and 413.4 ms for checkpoint intervals 1, 4 and 8. The storage saving is small for the tested states, while deeper chains cost more restore time. Descriptive p95 values mix a small set of identities and repeated warm restores; they are not production tail-latency estimates.

Exactness in these tests does not prove crash consistency, concurrent writer safety, behavior under eviction pressure or a favorable compression ratio for other workloads. Nor does it make prefix caching a new general mechanism. Run `native/experiments/run_studies.py states` before `native/round2/experiments/systems_research.py continuation`, since the latter uses the former's temporary DAGs. Evidence is `real_state_storage.json` and `state_continuation.json`. State snapshots are excluded from the release candidate and are regenerated during a native rerun.

## Lifetime-aware decoded-weight promotion

### Policy and comparisons

For a candidate with promotion cost $C$, saved time per future use $s$, predicted remaining uses $N$ and resident size $B$, the planner estimates net benefit $Ns-C$. It rejects nonpositive candidates, orders the rest by benefit per byte and greedily selects within a byte cap. Highest-stall and LRU-order policies use the same profitability filter. This is a heuristic for an indivisible selection problem; it has no optimality guarantee.

The first replay uses 12 equal-size layers and enumerates all 4,096 subsets for an oracle. The follow-up uses three differently sized real matrices, 432 policy replays, an eight-subset oracle and eight actual repeated-GEMV scenarios. Costs come from local measurements. The replay remains advisory and does not install a live retention policy into full inference.

### Results and boundary

Even with an accurate reuse forecast, heterogeneous LUT2 benefit-per-byte loses to highest-stall in eight of 24 comparisons, ties in 14 and wins in two. Maximum oracle regret is 131.421 ms. U8 ties highest-stall in all 24 accurate-forecast comparisons. These results rule out a blanket claim that the ratio heuristic is best. Divisibility, size heterogeneity and forecast error matter.

A live policy needs evaluation under an equal process-memory budget, including allocation overhead, interference and complete request latency. The replay does not supply such a result. Run `native/experiments/run_studies.py promotion`, then `native/round2/experiments/systems_research.py reuse` and `native/round2/experiments/systems_research.py promotion`. Evidence is `promotion_replay.json`, `matrix_promotion.json` and `reuse_crossover.json`.

## Technical proposals and retired claims

The five earlier drafts are supporting design notes for this report. Their
equations and proposed experiments remain useful; their scenario tables are
not additional measurements. This appendix states the part worth retaining
and the evidence required to promote it to a result.

### State capacity and storage layout

Fixed recurrent state removes context-length growth in that state. A
Transformer KV cache grows with context, but its physical access can be paged,
scanned and batched, and Transformer weights can also stream sequentially.
The earlier $L n_h T_{\rm random}$ expression assumes independent serialized
reads in one layer. It is a poor-locality scenario rather than an architectural
lower bound. A fair experiment compares weight and state bytes, page counts,
queue depth and complete memory use for implemented layouts. The old
bandwidth points have no released calibration trace and remain scenario
inputs. Paper 1 retains the derivation as technical background.

### Compression, decoding and thermal load

The earlier 256 MB to 25.61 MB example assigns its LUT payload, entropy ratio
and decode times. Two index bits do not include codebooks, group extrema,
sparse positions, headers, padding or expanded intermediate buffers. The
useful design rule is to count a complete encoded record and its decode path
before claiming a storage or speed ratio. At offered rate $\lambda$, a simple
serial read model gives $D=\min(1,\lambda b/BW)$ for duty cycle. Fewer bytes
can reduce duty at fixed demand; a saturated device can remain fully active.
The illustrative RC equation gives 63.2 degrees C at 10% duty and 104.0 at
50%, without predicting any measured SSD temperature. Paper 2 keeps this
conditional calculation.

### Scheduling and prediction

The useful scheduling constraint is one shared bandwidth and compute budget.
The old MTP accepted counts, 2.29, 2.07, 4.51 and 5.08, and the 88% gate hit
rate were assigned inputs. Throughput requires charging draft generation,
tree verification, rollback and state copies as well as accepted tokens. An
unpruned ternary tree through depth six contains 1,092 non-root nodes. Dense
layer order is known, so a gate predictor needs a trace-based comparison
against deterministic read-ahead and must charge wrong and late reads. The
new shared-sweep results in the main text test an implemented schedule; they
do not validate the speculative or gate-prediction proposals in Paper 3.

### Updates and resilience

Append-only adapter logging and application-layer erasure coding are
reasonable candidates for model arrays. Their old update-byte endpoints and
927/1,218/5,300/6,984 ms recovery times are direct inputs. A measured update
study must include durable version publication and amortized compaction;
application writes and NAND writes need different counters. A recovery study
must derive failure detection, survivor reads, decoder work and destination
writes, and distinguish bytes reconstructed in RAM from durable redundancy
restored on a replacement drive. Paper 4 retains this design proposal.

### BlockPack

The goal of serving all required Engram head embeddings from one extent
raises a genuine layout problem. The local inequality $Ks\leq B$ does not
show that overlapping multi-head hash rows admit a global one-copy layout.
Duplication, update propagation and complete concatenated-output equality
must be accounted for. The old synthetic benchmark shares cold IDs across
heads and uses independently generated variant payloads, so it does not
establish Engram equivalence. Its Windows three-seed replication is withdrawn
because missing binary read mode truncated the payload. Fixing that file
mode alone does not repair the semantic comparison. BlockPack remains a
supporting proposal until a layout construction and equality-checked logical
dataset exist.

### Manuscript relationship

The main report contains the project's measured findings and their limits.
The precision companion is a focused account of the same numerical data and
must disclose that overlap in any independent submission. Papers 1 through 4
and BlockPack are technical notes connected to this appendix, not five
independently validated research contributions. None is presented as
submission-ready on the strength of a scenario sweep.
