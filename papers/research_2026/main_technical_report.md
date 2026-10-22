# SSD-RWKV: Architecture and bounded evaluations of memory-conscious recurrent inference

## Abstract

This report describes an RWKV-7 inference engine that separates weight storage, memory residency, execution and recurrent session state. It documents pack formats, grouped codecs, layer streaming, shared layer sweeps and state persistence, then evaluates six local questions on one 0.1B checkpoint and CPU host. The strongest result concerns control precision. Preserving normalization at its native value reduces the change in next-token loss under group-128 U8 control quantization from +0.1628 to -0.0021 nats per target on endpoint windows and from +0.1998 to +0.0034 on midpoint windows. Five supporting evaluations find that residual repairs improve an otherwise poor LUT layout, decoded-weight reuse has shape-dependent crossovers, shared sweeps benefit short simultaneous sessions, exact continuation works on tested trajectories, and promotion heuristics can lose to a simpler baseline. These studies use different paths and do not establish an end-to-end speed or memory advantage. The report provides the measured scope and reproduction procedure for each claim.

## Introduction

A recurrent model keeps a state whose size is independent of the consumed context length for a fixed architecture. Its weights can still exceed a device's practical memory budget. Concurrent sessions also multiply state storage, while compressed weights introduce decoding costs and numerical error. These costs belong to different parts of the runtime and should be measured separately.

SSD-RWKV explores those decisions in a single engine. A pack describes how to locate and decode tensors. A provider decides what stays in memory. A backend executes model operations. Session state can be saved and restored independently of the weight store. This separation permits resident, partial-resident and streaming configurations without changing the mathematical model interface.

The report has two purposes. It documents the full design, including mechanisms outside the six local experiments. It then states the evidence for six bounded questions, with the five supporting studies in Appendices A through E. A companion paper develops the recurrent-control precision result in detail using the same evidence. We claim no priority for lookup tables, residual quantization, weight offload, batching, state caching or benefit-per-byte selection as general ideas.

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
Native CPU backend & RWKV native bridge and grouped formats & Numerical, batching and state studies on 0.1B\\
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

All six studies use engine revision `8ded4aa7f491843831dd750d1592cdcb5859aa38` and one available 0.1B RWKV-7 checkpoint. The host was Windows 11 on an Intel Core Ultra 7 258V. The environment recorded Python 3.14.3, PyTorch 2.13.0+cpu, OMP/MKL/RWKV threads 4/4/1 and seed 20261021. These are shared conditions, so the studies are not independent confirmations across models or machines.

The text pilots use four windows from each public preprocessed WikiText-2 and Penn Treebank test file. Every window resets state, consumes 32 context tokens and scores 128 targets. A pilot contains 1,024 targets. Endpoint starts use `linspace(0,L-161,4,dtype=int)`. Midpoint starts use `floor((i+0.5)*(L-161)/4)`, fixed before reading the follow-up results. Recorded windows contain 161 tokens, of which the first 160 are used. Training overlap is unknown, and no standard whole-corpus perplexity claim follows.

Loss contrasts pair the same windows and tokens. Conditional intervals use 5,000 resamples of eight windows, seed 20261021. They quantify sensitivity within those windows rather than population uncertainty or equivalence. Numerical experiments encode and reconstruct selected tensors before dense native upload. They do not measure packed-runtime speed. Timing studies use warm local payloads and their own paired protocols. No experiment establishes physical SSD traffic or a joint system speedup.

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

With dense normalization, group 32 gives +0.0019 nats on endpoint windows and -0.0002 on midpoint windows. Its direct contrasts against dense-normalization group 128 have opposite signs and intervals spanning zero. The evidence therefore supports preserving normalization in this configuration; it does not establish a need for finer groups afterward. The endpoint all-U8 group-32 and group-128 dense-normalization treatments were exploratory completions. The midpoint pilot uses the same source files and does not supply an independent-corpus replication.

The companion paper provides the complete family table, codec details, treatment chronology and precision-specific limitations. Both documents describe the same experiment. Neither establishes broad quality equivalence or a new general quantization algorithm.

## Synthesis and open questions

The experiments separate three decisions that a single compression ratio cannot answer. A tensor's numerical role affects whether it should be compressed. The layout determines how bytes are spent on indices, local values and corrections. Execution reuse determines whether decoding is worth retaining in RAM. Concurrency and state storage then add independent scheduling costs.

The supporting results expose useful failures. Equal-byte repairs improve a poor LUT baseline but leave a large loss penalty. Decode-once wins after four measured uses for LUT2 on three matrices, while U8 often has no crossover through 32 uses. Shared sweeps improve completion time for simultaneous short requests, without establishing arrival-time fairness. Exact state restoration succeeds on the tested trajectories, but longer delta chains cost more time. A benefit-per-byte heuristic loses some heterogeneous cases even with an accurate reuse forecast.

These observations do not combine into an end-to-end claim. The quality studies use dense uploads, the kernel studies use isolated matrices, and the promotion study uses replay. A joint evaluation would need a quality-qualified compact pack, an equal process-memory budget, physical I/O counters and complete request traces. It should include unequal lengths, arrivals, cache pressure and tail latency. Larger checkpoints and independent text are needed before generalizing the precision result.

## Reproduction and availability

The engine source is at [the project repository](https://github.com/Kaboomlolxd/SSD-RWKV-engine). A separate prepared research artifact contains immutable JSON evidence, token-window specifications, input hashes, protocol records and adapted experiment scripts. It excludes model weights, native binaries, complete downloaded corpora and state snapshots. Local release candidates have no registered DOI or arXiv identifier at preparation time. Public deposition and the evidence artifact's data rights statement remain release steps.

The artifact's evidence-only analysis recomputes loss means and paired intervals from per-target records. Run it without a checkpoint or native backend:

```text
python analyze_evidence.py
```

Native reruns use a separate `native/` workspace and write there. Set `RWKV_RESEARCH_REPO` to a checkout of the measured engine revision. The artifact guide gives model URLs, complete hashes, path overrides, native build requirements and the per-study commands. Appendices A through E identify their commands. Run timing studies sequentially on an idle host. The reported measurements remain the original evidence, not a clean-machine reproduction claim. The evidence-only reanalysis and portable manuscript compilation were performed during this revision.

This manuscript, Appendices A-E and its author-created figure are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The engine and research scripts retain their separate PolyForm Noncommercial 1.0.0 terms; third-party inputs retain their original rights. The artifact's raw-evidence data rights statement remains to be finalized before public deposit.

## Conclusion

SSD-RWKV separates storage, numerical representation, execution reuse and recurrent session state. Its strongest measured result is a control-precision contrast in one RWKV-7 checkpoint. Five supporting evaluations document local tradeoffs and failures. The current evidence supports specific implementation decisions and reproducible follow-up questions. It does not yet establish a broadly superior inference system.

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
\caption{Warm shared-session evaluation. Ratio is singleton total median divided by shared total median. The equality check covers decoded text.}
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
