# SSD-RWKV: Shared execution, serving tradeoffs, and weight precision in CPU recurrent inference

## Abstract


Layer-outer execution shares recurrent-model weights across independent CPU sessions. On a staggered HTTP trace for RWKV-7 0.1B, grouping queued calls within one process reduced median completion time from 61.12 to 47.51 seconds and provider bytes by 30%, with matching responses and essentially the same peak private commit. A separate worker-pool comparison measures the memory cost of replication. For a 2.9B pack, a 35.5 KB plan replaced the 5.90 GB native file at deployment. Fetching grouped-U8 embeddings by row let the model complete both trials at a 3.5 GiB private commit cap where both dense-embedding trials failed. At 5 GiB the row path reduced peak commit by about 27% with bitwise matched logits and state. We measure device traffic separately from provider bytes, and compare prediction fidelity across weight formats and precision allocations. The raw outcomes concern one Windows CPU host and specific workloads.

## Introduction

Recurrent language models use a fixed-size state as context grows. Their weights can still exceed an application's memory budget. Compression reduces the weight payload, but also introduces numerical error and decoding work. An implementation must decide where to spend precision and when to reuse a loaded layer.

Consider a CPU service that handles independent recurrent-model sessions. Processing every request to completion in turn reloads or revisits the same model weights. A layer-outer schedule applies each weight layer to all active sessions before moving on. Does that reduce completion time enough to matter, what happens to request queueing and memory when concurrency instead uses separate workers, and how does packed-weight precision affect the quality of the model being served? We answer these questions in one implementation and distinguish measured results from the broader properties that still require external validation.

Here a full-precision slot stores one vector in its original BF16 format. We study a packer that also compresses small vectors; a system that already stores all such vectors densely faces a different choice. We publish the selected tensor names for both checkpoints, so the policies can be reused without repeating calibration.

The main contribution is an empirical characterization of packed recurrent inference across weight sharing, independent worker serving, and model quality. A precision-allocation study compares complete packs against a fixed rule and a calibration-based competitor. Separate experiments ask whether measured distribution changes alter decisions on English agreement pairs. The implementation and resource measurements let another group test whether the mechanisms and tradeoffs transfer to their hardware and workloads.

## Related work

RWKV and RWKV-7 define the recurrent models used here [@rwkv,rwkv7]. Earlier work already quantizes recurrent language models to low bit widths [@recurrentquant]. RWKVQuant is the closest comparison. It uses weight-distribution proxies to select scalar or vector representations and optimizes codebooks for element-wise multiplication [@rwkvquant]. We instead fix an affine-U8 codec and vary which controls retain their native values. Its headline experiment quantizes RWKV-6-14B to about three bits, a different architecture version and byte budget. We have not reproduced its complete method on these checkpoints. Keeping normalization in floating point is already normal practice in matrix-oriented quantizers. For example, the [native quantizer used by this project](https://github.com/Kaboomlolxd/rwkv.cpp/blob/33fb428712cf64ecc1c11a193036a41fb2ebe71a/rwkv_quantize.inc) limits quantization to eligible two-dimensional tensors. The question here is narrower: in a pack that encodes small controls too, what happens if the same storage is spent on a different set of vectors?

Quamba, Quamba2 and MambaQuant address quantization sensitivity in selective state-space models through scaling, rotations and grouping [@quamba,quamba2,mambaquant]. GPTQ, AWQ and SmoothQuant study post-training quantization more broadly [@gptq,awq,smoothquant]. HAWQ-V2 uses Hessian trace information to allocate precision between layers [@hawq2]. Our calibration baseline ranks equal-width vectors by first-order changes in observed-token loss. We do not claim a new general principle for mixed precision; we test whether a data-dependent rule improves on a simple normalization rule when both have to fit the same serialized RWKV-7 weight file.

FlexGen, LLM in a flash and InstInfer study inference with constrained memory and storage [@flexgen,flash,instinfer]. PagedAttention and Marconi address serving memory and prefix reuse [@paged,marconi]. AQLM, SpQR, SqueezeLLM and LUT-GEMM study compact representations and their execution [@aqlm,spqr,squeezellm,lutgemm]. Our systems evaluation measures how these implementation choices behave in one CPU recurrent engine.

## Engine design

### Representation and execution

A pack manifest records each tensor's identity, shape, codec, offset, length and residency. The weight provider locates the payload and manages its cache entries. Staging either reconstructs a dense tensor or passes a supported packed representation to the native backend. The backend updates recurrent state and produces logits in the engine diagram.

```latex
\begin{figure}[!htbp]
\centering
\fbox{\small Weight pack}\ $\longrightarrow$\
\fbox{\small Provider/cache}\ $\longrightarrow$\
\fbox{\small Staging/codec}\ $\longrightarrow$\
\fbox{\small Native execution}
\caption{Weight execution path. Session state has separate ownership from the provider cache and staging buffers.}
\label{fig:engine}
\end{figure}
```

Resident mode keeps weights in memory; streaming mode supplies layer payloads as needed. Partial residency retains a subset. Grouped U8 stores one index per element and FP32 group extrema. LUT2 uses two-bit indices into four values per group, plus codebook bytes. Pack validation checks model and runtime identities. Prediction quality must still be measured for the resulting model.

### Memory and session reuse

Provider storage, decoded tensors, native allocations and session state have separate owners. A provider cache limit therefore bounds only part of process memory. Mapped address space, resident file pages and operating-system cache are different quantities. We measure active weight bytes, required model files, process working set and request time separately.

For concurrent requests, a layer-outer schedule applies each loaded layer to every active session before advancing. It reuses weights while retaining distinct states. If a full sweep requests $B$ bytes, $N$ sequential requests of $T$ decode steps issue $NTB$ logical provider bytes, whereas a shared schedule can issue $TB$. Prefill, cache hits and unequal completion lengths change this count. Physical device reads depend on the operating system.

A saved session contains recurrent state, model identity and the native pending-token convention. The engine also supports exact XOR deltas between state checkpoints. These mechanisms allow state storage to vary independently of weight representation.

## Experimental methods

### Models and workloads

We use 0.1B and 2.9B RWKV-7 checkpoints on Windows 11 with an Intel Core Ultra 7 258V, Python 3.14.3 and PyTorch 2.13.0+cpu. The main experiments cover control precision, normalization components, complete inference and shared sessions. Appendix A reports the earlier precision pilots. Each study retains its protocol, token identities and relevant source hashes.

The earlier studies use preprocessed WikiText-2 validation, Penn Treebank validation and Tiny Shakespeare. The matched-budget study adds four previously unused evaluation files: Austen's Emma, Melville's Moby-Dick, the HTTP Semantics specification (RFC 9110) and the CPython 3.13 release notes. State resets before each window and horizon; each model sees the observed input tokens. Overlap with checkpoint pretraining is unknown.

```latex
\begin{table}[!htbp]
\centering\small
\caption{Text evaluation protocols. Context and targets are tokens per window; totals are per checkpoint and policy. The last row reuses the same targets at two horizons and gives the count per horizon.}
\label{tab:workloads}
\begin{tabular}{@{}lrrrr@{}}
\toprule
Study & Windows & Context & Targets & Total targets\\
\midrule
Control precision, 0.1B & 12 & 64 & 256 & 3,072\\
Control precision, 2.9B & 6 & 64 & 128 & 768\\
Components, 0.1B & 6 & 256 & 512 & 3,072\\
Deployed pack, 2.9B & 6 & 64 & 64 & 384\\
Matched budget, both sizes & 12 & 32/256 & 48 & 576\\
\bottomrule
\end{tabular}
\end{table}
```

### Controlled precision interventions

For each control treatment, we encode selected tensors, reconstruct them and upload dense tensors to the same native evaluator. Projection matrices, embeddings, vocabulary head and input tokens remain fixed. We restore all controls before each treatment and check that a dense round trip preserves logits and state exactly. The experiment measures the effect of replacing parameter values. It does not execute a packed control kernel or measure runtime memory savings.

The primary comparison uses grouped affine U8 with group size 128, either for all controls or with normalization preserved. Component treatments separately preserve normalization scales, biases, attention normalization or block normalization. Source normalization values on the small checkpoint are BF16, stored in FP32 native slots. Floating-point checks test source restoration and FP16 rounding without changing accumulation precision.

For policy $p$, let $\bar\ell_{w,p}$ be the mean negative log probability in window $w$. We report the paired loss difference

```latex
\begin{equation}
\Delta\ell_p=\frac{1}{W}\sum_{w=1}^{W}
\left(\bar\ell_{w,p}-\bar\ell_{w,\mathrm{reference}}\right).
\end{equation}
```

All windows within a study have the same target count, so averaging windows gives the same result as averaging targets. We use 5,000 paired-window bootstrap resamples for conditional 95% intervals. These intervals describe variation among the selected windows. They do not estimate uncertainty over checkpoints or unseen corpora. The component study is exploratory: we fixed its protocol before scoring, with the earlier results already known.

### Complete requests and shared execution

The deployed comparison executes the existing 2.9B grouped-U8 g32 pack through native layer streaming, with resident FP16 and Q4_K comparators through the same generation API. Provider and native layer caches, prefetch, prefix reuse and persistent decode caches are disabled. The g32 embedding and vocabulary head are materialized as FP32 globals, each occupying 671,088,640 bytes. Representation and execution change together in this comparison.

We time each configuration in three fresh processes, rotating configuration order. Each process reads its required model payloads before load, then generates 16 tokens twice from the same prompt. Native, OMP, MKL, OpenBLAS and PyTorch thread counts are four. Windows process counters and 25-ms samples record current and lifetime peak working set. The files are warm during measurement. A later exploratory pread cohort uses three additional processes with the same request protocol.

The shared-execution study uses one loaded 0.1B engine, unequal prompts and 16 output tokens per session. It compares sequential singleton calls with batches of one, two and four through the same API, using five alternating paired trials after warm-up. A separate diagnostic captures every internal session's logits and state at 112 predicted-token positions. Its instrumentation copies outputs without changing arithmetic and supplies no timing result.

### Comparing serving policies on one HTTP workload

We add a bounded, opt-in queue that shares layers across independent HTTP completions on one ChatRWKV CPU engine. It takes up to four adjacent queued requests with the same output budget and waits up to 120 ms after the oldest request arrives when the engine is available. One request uses the singleton implementation. We compare this policy to one ordinary worker and to four independent workers at the same endpoint, using the same 0.1B BF16 pack and two CPU library threads per engine. Each configuration runs as a fresh process tree under a 6 GiB Windows Job private commit limit. Startup and four warm-up calls precede each trace. The controller issues twelve non-streaming greedy requests over 12.5 seconds with unequal prompts and five- or eight-token limits. The protocol varies configuration order across three repeated trace cohorts.

We compare exact decoded response text and token usage at each position, time from the start of the trace to its final response, request latency, Job peak commit, and logical provider bytes. Shared group bytes are counted once per batch ID. Four workers may use more aggregate CPU parallelism than the single-engine configurations. Request percentiles describe these traces, and there are no first-token delivery measurements.

In a separate control we replay the same twelve arrivals with the same single-process queue at batch limits of one and four. Both policies set collection wait to zero; the larger limit can group only adjacent equal-budget requests already waiting at dispatch. Each arm uses two configured CPU library threads and the same 6 GiB private commit cap. Three paired trials alternate order, with four identical sequential warmup calls before each measured trace. The control removes worker replication and deliberate collection wait as explanations for differences between those arms.

### Enforced private commit budget

We compare four native CPU configurations of the same 2.9B source checkpoint: resident FP16, resident Q4_K, and the same streamed U8 g32 pack with either a dense or packed vocabulary head. Both streaming configurations load the 35,504-byte plan, use mmap, and disable layer and decode caches and prefetch. All configurations use four native and library threads. We assign each fresh worker to a Windows Job Object before it imports the engine and apply an aggregate private commit limit of 3.5, 5 or 9 GiB. Each of the 12 cells runs one fixed FIFO trace of three independent greedy requests arriving 0, 2 and 4 seconds after load, with 12 tokens per request.

The primary outcome is completing all 36 tokens with the verified execution path, zero exit status and no observed Job memory limit message. We record process working set, Job peak private commit, per-request timing and token IDs, alongside errors and allocation diagnostics. File-backed pages, system cache and controller memory are outside the Job cap. Cache state is uncontrolled. This is an in-process service trace with one execution lane; it does not measure HTTP, shared scheduling or tail latency.

A follow-up holds the packed vocabulary head, native DLL, mmap pack, and FIFO workload fixed. One arm materializes the entire 65,536 by 2,560 input embedding table. The other fetches each requested row's quantized bytes and scales from the same pack, preserves the original BF16 rounding, and converts the row to FP32 for inference. It decodes duplicate IDs only once per lookup. We run two fresh processes per condition at 3.5 and 5 GiB, reversing arm order for each repeat. Each successful request is checked by token IDs and byte digests of the final logits and recurrent state.

A separate six-process study uses the same native configuration with 32- and 256-token prompts containing four repeated IDs or entirely distinct IDs. Each process performs an eight-token warmup and then generates two tokens per prompt. We compare both embedding paths twice at 5 GiB and run the row path twice at 3 GiB, reversing prompt order in the second round. An encoder shim supplies the controlled IDs. We time embedding selection separately from prefill and check embeddings, outputs and logical provider bytes.

### Complete-pack normalization policy

As a follow-up to the 12 November deployment study, we build two full 2.9B packs from the same checkpoint using layer-grouped layout and grouped affine U8 with group size 32. The uniform pack encodes every tensor. The mixed pack retains source BF16 values for `ln0`, `ln1`, `ln2`, `att.ln_x` and `ln_out` weights and biases, encoding all other tensors with the same U8 codec. We verify byte identity for all non-normalization payloads and exact source values for preserved tensors. The output normalization entries extend the block-control inventory used in the dense-upload intervention.

Both packs score the existing six 64-context/64-target windows (384 targets) against the saved FP16, Q4_K and production g32 records. Those windows and earlier scores were known before this follow-up; it tests integration on the recorded workload rather than an independent confirmation set. The separate qualification probe uses the existing three-prompt, eight reference-greedy token protocol and unchanged thresholds for top-10 overlap, KL divergence and recurrent-state relative L2. It covers 27 comparison positions and does not establish general task quality. The uniform pack is scored diagnostically after failing qualification; we issue a certificate and run three fresh-process request trials only for the passing policy. Each request includes prefill and 16 generated tokens; the recorded engine still requires the FP16 file to construct its layer plan.

### Comparing allocations at the same byte budget

At each checkpoint we compare two complete g32 packs: one spends its BF16 budget on normalization, the other on a fixed random selection of equally wide recurrent control vectors. We select controls within each block without inspecting scores or tensor values; the last block also receives the output-normalization budget. All untouched records match the uniform pack byte for byte. Both the sum of record lengths and the aligned weight-file length match between policies. Uniform g32 and resident FP16 serve as additional baselines. The comparator controls for the amount of storage; it represents one allocation, not an optimized quantizer.

We froze tensor identities, text windows and analysis before scoring. Each of the four sources contributes three disjoint 48-token continuations. The same targets follow nested contexts of 32 and 256 tokens. The primary outcome is the within-window NLL difference (normalization minus control) at 256 tokens, reported separately by checkpoint. Secondary outcomes include the change in that contrast between horizons, KL divergence from the full FP16 next-token distribution to the candidate, top-one agreement, and relative L2 error in terminal recurrent state. Each pack scores known sequences by retaining the last 48 logit rows of a native layer sweep; a fixed prefix-replay check verifies that the rows predict the intended positions. Confidence intervals resample whole windows within source, pairing horizons and policies. Diagnostic inference issues no new qualification certificate or request-time result. In a separate exploratory check, we decode the same vectors from uniform U8 and sum squared differences from their stored BF16 values, before any native conversion.

### Choosing vectors from calibration text

We let every residual-width BF16 vector compete for the same slots, including all normalization scales and biases. On the original source checkpoint, let $g_{sw}$ be the gradient of mean next-token loss on snippet $s$ with respect to vector $w$. Let $e_w$ be that vector's BF16-rounded grouped-U8 reconstruction minus its source value. We score the vector by

```latex
\begin{equation}
S(w)=\frac{1}{8}\sum_{s=1}^{8}\left(g_{sw}^{\mathsf T}e_w\right)^2 .
\end{equation}
```

We square before averaging so opposite responses on different snippets cannot cancel. The top scores receive BF16 slots across the whole model, with ties broken by tensor name. Calibration uses 16 context tokens followed by 16 observed targets in each of eight excerpts: two per work from Austen, Carroll, Chesterton and Bryant. These are different files from the evaluation texts; overlap with model pretraining is unknown. The protocol and eligibility rule were fixed before selecting either mask. The earlier 0.1B normalization result was already known. This first-order rule ignores interactions among quantized vectors and matrices.

The primary comparison is calibrated minus normalization NLL on the same 12 native windows at context 256. For an independent outcome, we sampled 64 pairs apiece from four English agreement paradigms in BLiMP [@blimp]. We sum token log probabilities after a common initial token 0; neither length normalization nor an end token enters the score. A strict preference for the grammatical sentence counts as correct. The full task uses the same FP32 evaluator for source BF16 and decoded packed weights. The native engine has a different numerical path; the protocol separately checks the first sampled pair from each paradigm on each policy. Paired intervals resample whole windows within files or whole pairs within paradigms. We specified no equivalence margin.

We also checked the calibration gradients using forward evaluations at positive and negative perturbations, separately for all normalization vectors and their eligible complement. At one eighth of the full quantization-error step, all 32 group/snippet/checkpoint derivative signs agreed. Relative L2 discrepancy across the eight snippets ranged from 0.11% to 2.56% across groups and checkpoints. At a half step the normalization discrepancies rose to 21.10–28.14%, showing why the local derivative alone should not be read as a prediction of deployed loss. The primary comparisons are checkpoint-specific; intervals for the other outcomes are descriptive and are not adjusted for multiple comparisons.

## Results

### Shared execution

Sharing layers is faster than sequential singleton calls in every measured pair at two and four sessions. For four requests, the ratio of median completion times is 3.52 and logical provider bytes fall by 75%. Aggregate output rate, including prefill, is 5.698 tokens/s versus 1.619 sequentially. The batching table gives the medians; the figure shows individual paired trials and provider bytes.

```latex
\begin{table}[!htbp]
\centering\small
\caption{Warm 0.1B requests, 16 output tokens per session and five alternating paired trials. Times are medians in seconds. Ratio is singleton median divided by shared median. Provider bytes include prefill and are decimal GB.}
\label{tab:batching}
\begin{tabular}{@{}rrrrr@{}}
\toprule
Sessions & Singleton & Shared & Ratio & Provider GB, single/shared\\
\midrule
1 & 10.550 & 11.527 & 0.915 & 2.902 / 2.902\\
2 & 20.920 & 10.822 & 1.933 & 5.805 / 2.902\\
4 & 39.536 & 11.232 & 3.520 & 11.609 / 2.902\\
\bottomrule
\end{tabular}
\end{table}
```

A separate scale sweep on the same checkpoint and BF16 pack tested four-token continuations with 1, 2, 4 and 8 sessions. Four counterbalanced timing pairs at each size produced median independent-to-shared time ratios of 1.16, 1.76, 2.25 and 2.64, respectively. At eight sessions, aggregate generation throughput rose from 1.12 to 2.54 tokens/s. A separate token and provider-counter audit verified all 60 per-session output pairs, four generated tokens per session, and 20%, 50%, 65% and 72.5% fewer logical provider bytes at 1, 2, 4 and 8 sessions. The eight-session timing ratios ranged from 1.25 to 2.83 across four pairs. These short, warm-file-cache results extend the measured fixed-batch capacity curve; they do not measure physical device reads, online arrivals or fairness. Full records and the frozen protocol are in the [scaling evidence supplement](../evidence/2026-11-25-shared-scaling/RESULTS.md).

The same workload was repeated on the repository's two-layer 0.01B benchmark checkpoint. Median independent-to-shared time ratios were 1.97, 1.56, 2.33 and 2.05 at 1, 2, 4 and 8 sessions. Exact token outputs matched, and logical provider-byte reductions were again 20%–72.5%. The 0.01B batch-two timing interval includes no speedup and spans 0.63–3.43; its subsecond trials are noisy. This replication supports the expected reduction in provider requests on a second checkpoint. It does not establish timing transfer to larger production models because both models ran on the same CPU and backend, and the smaller is a tiny benchmark model. See the [0.01B supplement](../evidence/2026-11-25-shared-scaling-001b/RESULTS.md).

We also ran an exploratory replication on the RWKV-7a deep-embedding variant using the ChatRWKV pack-streaming path. At one, two and four sessions, two paired trials per size produced median independent-to-shared time ratios of 1.29, 1.96 and 2.63, with exact decoded-text parity and four tokens from each session. Logical provider-byte reductions were 20%, 50% and 65%, respectively. This extends the observation to a second RWKV-7 variant and a different model-loading path. It does not demonstrate transfer to another architecture or host. Its two-pair sample is descriptive, and the derived token-budget Boolean in the raw runner output is incorrect; the saved per-session token counts were independently audited and are reported in the [cross-variant supplement](../evidence/2026-11-25-shared-scaling-rwkv7a/README.md).

The timing trials check decoded-text equality. A separate diagnostic compares seven session trajectories at 112 positions, including the prefill endpoint and 15 consumed generated tokens. All token IDs and inspected state bytes match singleton references exactly. Logits differ slightly, with maximum absolute difference $3.815\times10^{-5}$ and relative L2 difference $3.308\times10^{-7}$. The public backend exposes only the first batch session's continuation state; the diagnostic inspects internal states for every session.

```latex
\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figures/shared_execution.pdf}
\caption{Warm 0.1B shared execution with 16 output tokens per session. Left: five paired completion-time ratios at each session count; diamonds mark the ratio of median times. Right: logical provider bytes for complete requests, including prefill. Provider bytes do not measure physical SSD reads.}
\label{fig:shared}
\end{figure}
```

This schedule helps when several fixed-length requests are ready together. We have not evaluated arrival-driven batching, fairness or tail latency.

### HTTP worker-pool serving

We also exercised the local OpenAI-compatible completion endpoint with synchronized request waves. Each worker owns an engine and model state; these calls are independent sessions, not the layer-shared API above. Across three waves at each concurrency, output text matched across worker counts and all 45 measured requests per configuration reported four generated tokens. No request failed or was rejected.

| Workers | One request (tok/s) | Two requests | Four requests | Eight requests | Worker RSS total (GB) |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.09 | 1.29 | 1.27 | 1.36 | 1.03 |
| 2 | 1.00 | 1.86 | 1.74 | 1.83 | 2.02 |
| 4 | 1.01 | 1.72 | 2.20 | 2.03 | 4.03 |

Four workers improve aggregate throughput 1.73x for four simultaneous requests and 1.49x for eight, with p95 client latency falling from 12.67 to 7.84 seconds at four requests and 23.48 to 16.35 seconds at eight. At one or two requests, four workers provide no benefit over a smaller pool. Across all waves, service p95 queue wait falls from 19.24 seconds with one worker to 7.90 seconds with four, while p50 time-to-first-token increases from 0.56 to 1.41 seconds. The four-worker pool uses almost four times the worker RSS of one. This gives a practical concurrency/memory tradeoff and shows that a worker count should follow expected load and available RAM. It is not a throughput guarantee for other machines or models.

The study also found that successful process-worker requests reported zero output tokens in OpenAI usage, because `generate_tokens()` did not set the request metric. That API now records the returned token count, and the repeated HTTP study verifies the per-request usage and aggregate server counter. The earlier worker-memory estimate was 0.552 GB per process versus about 1.01 GB measured. We increased the ChatRWKV CPU runtime allowance so the current estimate for this pack is 1.089 GB per worker. The recalibration comes from one host and remains an admission estimate rather than a hard memory cap. See the [HTTP worker study and engine follow-up](../evidence/2026-11-25-http-workers/RESULTS.md).

### Shared and replicated execution on the same HTTP trace

All 108 measured requests completed with identical decoded text and usage at each trace position. The shared engine formed five pairs and two singleton groups in every repeat. Compared with one worker, it reduced median trace completion from 74.82 to 45.40 seconds and logical provider work from 16.33 to 9.80 GB (40%). Four workers finished sooner in all three repeats, but used 4.125 GiB median peak Job commit versus 1.019 GiB for the shared engine. The one-worker total was 1.202 GiB. These figures include the service process tree; transport and process topology also differ between shared and worker paths.

```latex
\begin{table}[!htbp]
\centering\small
\caption{Medians across three traces per HTTP policy. The final response time starts at trace origin; p95 describes the 12 request latencies in each trace.}
\label{tab:httppolicies}
\begin{tabular}{@{}lrrrr@{}}
\toprule
Policy & Trace (s) & p95 (s) & Commit (GiB) & Provider (GB) \\
\midrule
One worker   & 74.82 & 60.57 & 1.202 & 16.33 \\
Shared queue & 45.40 & 31.51 & 1.019 & 9.80 \\
Four workers & 35.78 & 24.04 & 4.125 & 16.33 \\
\bottomrule
\end{tabular}
\end{table}
```

Trace time ranged from 72.30 to 74.96 seconds for one worker, 45.08 to 48.70 for sharing, and 18.40 to 36.45 for four workers. The variation in the four-worker traces makes their exact timing ratios uncertain. The shared path gives a middle choice for this workload: earlier completion than one worker, and lower private commit than replicating the engine. The [same-endpoint study and independent audit](../evidence/2026-11-25-http-shared-trace-v2/README.md) retain every request and the Job messages.

The zero-wait control separated grouping from process topology. On the same queue, the singleton and grouping policies finished in median 61.12 and 47.51 seconds, respectively (paired ratios 1.25--1.42; median 1.29). Grouping cut logical provider work from 16.33 to 11.43 GB (30%), with median peak Job commit of 1.019 GiB under both policies. Every grouping trial formed four pairs and four singleton groups; there were no groups larger than two on this trace. All 72 responses matched in decoded text and token usage at corresponding positions. The [queue control](../evidence/2026-11-25-http-queue-control/README.md) records the individual completions and batch sizes. This result applies to the given arrival stream, with a persistent backlog and compatible requests. The experiment does not establish the best batch limit, the effect of a 120 ms collection wait, or performance under a latency target.

### Pack-bound metadata plans

The native RWKV-7 layer-streaming backend previously needed an FP16 native checkpoint to discover tensor shapes and build its execution plans, even when the packed provider supplied the weights used for inference. We added a versioned metadata-only plan containing the 899 tensor descriptors and three integrity digests. For the tested 2.9B pack, the plan is 35,504 bytes, compared with the 5,898,633,804-byte FP16 checkpoint. The complete packed weight payload is 3,689,844,744 bytes. Counting just these two required model artifacts, replacing the full checkpoint with the plan reduces the stored total from 9,588,478,548 to 3,689,880,248 bytes (61.5%). The plan is bound to the pack manifest and weight file; the engine reuses the pack's verified artifact digest rather than hashing multi-gigabyte weights a second time.

On one four-token greedy request, native layer streaming with the plan produced the same token IDs, final logits and recurrent-state bytes as the full-checkpoint path. This validates execution parity for one packed RWKV-7 G1G artifact. Plan creation still requires access to the full native file; it is a deployment artifact that can be created once and distributed with the pack. In one non-counterbalanced pair, plan load took 8.96 seconds and native-file load took 10.09 seconds. These descriptive times are too limited to establish a faster load. It demonstrates that the engine can construct the tested plan without requiring the much larger native checkpoint at deployment. The result does not yet validate arbitrary RWKV-7 checkpoints or packs. The plan rejects a mismatched pack, and the source file was absent for one invocation on the same host; a separate clean host remains a follow-up check. The [plan evidence](../evidence/2026-11-25-native-plan/README.md) records the exact format and commands.

The format also worked with a BF16 pack for the 0.1B RWKV-7 G1D checkpoint. Its 339 descriptors occupy 13,264 bytes, replacing a 382,437,228-byte native FP16 file. On each of three additional four-token requests, the plan and checkpoint paths produced identical token IDs, final logits and recurrent-state bytes with native layer streaming verified. This extends compatibility to a second checkpoint and weight representation on the same backend and host. The [replication records](../evidence/2026-11-25-native-plan-small/README.md) preserve the exact inputs and output hashes.

In a separate local rebuild, a new 2.9B pack from the pinned PyTorch checkpoint reproduced the original weight payload byte for byte and all 1,062 tensor entries. The rebuilt manifest had different provenance bytes. We restored the three archived JSON files after verifying the payload, preserving the plan's exact binding. The reconstructed pack and supplied plan then reproduced the four generated IDs, final logits and recurrent state of the original full-checkpoint reference. The [reconstruction record](../evidence/2026-11-25-native-plan-pack-rebuild/README.md) verifies the deployment recipe on the original host.

A [clean Fedora WSL2 build](../evidence/2026-11-25-native-plan-fedora-wsl-v2/README.md) used the standalone source snapshot and the verified 0.1B BF16 inputs. Within Fedora, the plan and native checkpoint produced exact token, logit and state agreement on all three replay prompts. Across Windows and Fedora, generated IDs matched for all three prompts, while final logit and state digests differed. A [follow-up array replay](../evidence/2026-11-25-native-portability-magnitude/README.md) reproduced the original per-platform digests and found maximum absolute differences of 0.00910--0.01487 in final logits and 0.00727--0.00976 in state, across the three prompts. All final logit argmax IDs matched. This compares complete platform stacks on the same physical computer, with no cross-machine result or evidence of a general numerical tolerance.

### Deployment under an enforced private commit budget

At 5 GiB, both streamed U8 variants and resident Q4_K completed the trace, while resident FP16 failed to load. Choosing the packed vocabulary head reduced peak Job commit from 4.382 to 4.061 GiB, with identical token IDs for all three requests at both 5 and 9 GiB. Packed-head peak process working set still reached 5.20 GiB under the 5 GiB cap. Q4_K finished the three requests in 6.79, 13.48 and 19.31 seconds from their respective arrivals at 5 GiB, versus 19.22, 32.51 and 52.39 for packed-head U8. With one trace per cell and uncontrolled cache state, these timings describe that run. The earlier matched-input text evaluation separately quantifies the cost in fidelity of using the resident Q4_K artifact.

```latex
\begin{table}[!htbp]
\centering\small
\caption{Completion and successful peak Job private commit, in GiB, for one 2.9B trace per original configuration and cap. All failure cells logged a Job memory limit message.}
\label{tab:commitbudget}
\begin{tabular}{@{}lccc@{}}
\toprule
Configuration & 3.5 GiB cap & 5 GiB cap & 9 GiB cap \\
\midrule
Resident FP16 & Fail & Fail & 7.524 \\
Resident Q4\_K & Fail & 4.148 & 4.148 \\
Streamed U8, dense head & Fail & 4.382 & 4.382 \\
Streamed U8, packed head & Fail & 4.061 & 4.061 \\
\bottomrule
\end{tabular}
\end{table}
```

At 3.5 GiB, both streaming variants hit a 640 MiB temporary allocation in grouped-U8 decoding. Resident Q4_K hit a 20.6 MiB recurrent-state copy during request execution; resident FP16 encountered a native access violation after its weight-buffer allocation was refused. These failure stages identify work that payload size and steady-state memory cannot explain. The [cap protocol and raw records](../evidence/2026-11-25-native-commit-budget/README.md) retain the OS notifications, diagnostics and completed request outputs.

The first engineering replay removed a duplicate float32 cast and guarded the resident model-buffer allocation. Both streaming paths completed again at 5 GiB with unchanged tokens. The packed-head peak fell from 4.061 to 3.740 GiB, while the dense-head peak stayed at 4.382 GiB to three decimals. At 3.5 GiB both streaming paths still ended in access violations after Job limit notifications. Guarded resident FP16 instead returned an explicit allocation error for a 5,928,038,400-byte CPU buffer. The [first replay](../evidence/2026-11-25-native-commit-replay/README.md) retains these results; it changed two pieces of code and ran one trace per cell.

With the packed head held fixed, fault traces put both dense-embedding failures at the BF16 conversion during full-table grouped-U8 decode. The row path completed both 3.5 GiB trials, while dense lookup completed neither. At 5 GiB both paths completed: median peak private commit fell from 3.740 to 2.738 GiB, about 27%. Tokens, final logit bytes and recurrent state bytes match at every corresponding request across successful runs. The 3.5 GiB row runs still reached about 4.29 GiB peak process working set, which includes mapped pages. The [row-lookup ablation](../evidence/2026-11-25-native-row-embedding/README.md) supports the lower private commit claim for this trace; it does not establish a requirement for installed RAM or a general speedup.

Both row runs at 3 GiB completed all four controlled prompts, with 2.737 GiB peak private commit and about 4.29 GiB peak working set. At 5 GiB all four processes completed and the median commit reduction was 26.8%. Embedding, token, final logit and recurrent state digests agreed across all 24 measured requests by prompt. For the 256-token prompts, prefill took 98.9--166.9 seconds; embedding lookup accounted for at most 0.054% of measured prefill. After warmup, reading 256 distinct embedding rows and two generated rows added 825.6 KB of logical provider traffic to a 9.81 GB request. With four distinct prompt IDs plus two generation reads, the increment was 19.2 KB. The [context extension](../evidence/2026-11-25-native-embedding-context/README.md) uses synthetic token IDs with no 3 GiB dense arm. It supports feasibility under a private commit cap, while the long prefill times limit interactive use at this configuration.

### Normalization preservation

Preserving normalization improves every selected window on both checkpoints. Relative to quantizing all controls with U8, mean loss falls by 0.202533 nats per target on 0.1B and 0.970192 on 2.9B. The conditional intervals are $[-0.251348,-0.156158]$ and $[-1.283202,-0.626679]$. The precision table gives the byte costs, and the paired contrasts are plotted below.

```latex
\begin{table}[!htbp]
\centering\small
\caption{Normalization preservation under group-128 U8. Loss increases are relative to native inference, in nats per target. Extra encoded control bytes are 166,352 for 0.1B and 1,457,328 for 2.9B.}
\label{tab:precision}
\begin{tabular}{@{}lrrrr@{}}
\toprule
Checkpoint & All U8 & Preserve norm & Extra bytes, \% & Penalty removed\\
\midrule
0.1B & $+0.203589$ & $+0.001056$ & 2.88 & 99.48\%\\
2.9B & $+0.974424$ & $+0.004232$ & 1.43 & 99.57\%\\
\bottomrule
\end{tabular}
\end{table}
```

Penalty removal is $1-d_P/d_Q$, where $d_P$ and $d_Q$ are the observed preserved and all-U8 loss increases. The byte increment is $(B_P-B_Q)/B_Q$ for their complete encoded controls. The percentages refer to loss penalties and encoded bytes. Leaving out any source file preserves the direction of the aggregate effect.

```latex
\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figures/precision_followup.pdf}
\caption{Normalization preservation on the two checkpoints. Left: paired loss change relative to all-U8 controls. Right: residual loss change relative to the native reference. Bars show conditional 95\% window-bootstrap intervals. The panels use different horizontal scales.}
\label{fig:precision-followup}
\end{figure}
```

Refining the remaining controls gives a smaller and less consistent gain. Reducing their groups from 128 to 32 costs another 1,008,432 encoded bytes on 0.1B after normalization is preserved. The October loss contrast is $-0.00136$ nats, while the earlier pilots give opposite signs. We did not run the analogous group-32 control intervention on 2.9B. For these measurements, preserving normalization is the better first use of additional bytes.

### Component precision at equal bytes

The component experiment shows that the choice of values matters even at equal bytes. Preserving biases gives 0.124876 lower mean loss than preserving scales, with both policies using exactly 5,860,112 encoded control bytes. Preserving all normalization values gives lower loss again for another 83,176 bytes. The component table and figure summarize these results.

```latex
\begin{table}[!htbp]
\centering\small
\caption{Exploratory 0.1B component interventions, 3,072 targets per policy. Other controls use group-128 U8. Loss changes are relative to native inference; bytes include codec headers and native stored bytes for preserved values.}
\label{tab:components}
\begin{tabularx}{\linewidth}{@{}Xrr@{}}
\toprule
Control policy & $\Delta$ loss, nats/target & Encoded control bytes\\
\midrule
All U8 & $+0.314384$ & 5,776,936\\
Preserve all normalization & $+0.003139$ & 5,943,288\\
Preserve normalization scales & $+0.137577$ & 5,860,112\\
Preserve normalization biases & $+0.012701$ & 5,860,112\\
Preserve attention normalization & $+0.011736$ & 5,830,888\\
Preserve block normalization & $+0.305369$ & 5,889,336\\
\bottomrule
\end{tabularx}
\end{table}
```

Full preservation improves every window relative to all-U8, with paired mean $-0.311246$ nats and interval $[-0.402727,-0.218667]$. Each consecutive 128-target segment also favors preservation. The bias and location treatments overlap, so we cannot add their effects or identify a single dominant tensor from these comparisons.

```latex
\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figures/normalization_components.pdf}
\caption{Component treatments on six 0.1B windows. Left: mean loss change relative to native inference, conditional 95\% window-bootstrap intervals and individual window effects. Right: additional encoded control bytes relative to all-U8. Scales and biases have the same byte cost.}
\label{fig:components}
\end{figure}
```

Restoring BF16 values changes no native payload or target loss because the source values are already BF16. FP16 rounding changes three normalization payloads and adds $0.0000305$ nats per target. The result favors protecting the source values from this U8 codec. It does not imply that normalization always needs FP32.

### Complete inference configurations

The g32 pack has lower loss than the local Q4_K artifact in all six deployment windows. Mean loss is 2.596284 nats per target for g32, 2.592528 for FP16 and 2.751651 for Q4_K. The g32 and Q4_K top-one predictions agree with FP16 at 97.92% and 82.81% of targets. Their loss-increase intervals are $[-0.003165,0.011839]$ and $[0.109725,0.206146]$. These are prediction comparisons on selected text; agreement with FP16 is not task accuracy.

```latex
\begin{table}[!htbp]
\centering\small
\caption{Executed 2.9B configurations. Payload and peak process working set are decimal GB. Times are medians of three fresh processes, in seconds; each request includes prefill and 16 output tokens. Loss changes use 384 targets. The later pread cohort has only a 64-target quality diagnostic, denoted by a dash.}
\label{tab:deployment}
\setlength{\tabcolsep}{4pt}
\begin{tabularx}{\linewidth}{@{}Xrrrrrr@{}}
\toprule
Configuration & Payload & $\Delta$ loss & Load & First & Repeat & Peak\\
\midrule
FP16 resident & 5.899 & $0$ & 14.658 & 6.513 & 6.447 & 6.625\\
U8 g32, mmap & 3.690 & $+0.003755$ & 7.559 & 17.136 & 12.863 & 6.382\\
Q4\_K resident & 2.281 & $+0.159123$ & 11.097 & 4.864 & 4.771 & 3.008\\
U8 g32, pread & 3.690 & --- & 7.166 & 89.489 & 75.976 & 2.875\\
\bottomrule
\end{tabularx}
\end{table}
```

The smaller payload does not translate into a comparable memory reduction. The g32 payload is 37.45% smaller than FP16, yet its mmap peak working set is only 3.66% lower. Dense globals, temporary tensors, native allocations and resident file pages all use memory. The streaming command also needs the native FP16 file to construct its plan. The two large model files total 9,588,478,548 bytes before metadata, so this configuration does not reduce installation size. Resident comparators open the compact mapping for common metadata but execute only their native weights, with zero provider streamed bytes.

Repeated requests take 6.278 to 6.499 seconds for FP16, 12.743 to 14.949 for g32 mmap, and 4.596 to 4.949 for Q4_K. Within each process, both requests generate identical token IDs. Q4_K is the fastest primary configuration and uses the least process memory, at the cost of higher loss. The g32 pack tracks FP16 more closely but takes longer to execute. The deployment figure summarizes these differences.

Using pread lowers median peak working set by 54.95% relative to mmap, but repeated requests take 5.91 times as long. Median peak private commit remains 4.821 GB. The pread path copies transient read buffers; mmap can borrow packed payloads. The first 64-target quality window matches mmap exactly but takes 303.62 seconds rather than 50.87. We stopped the remaining quality pass and recorded the deviation, then fixed a separate protocol before running three pread timing trials. These cohorts ran consecutively. The working-set comparison excludes system-wide cache use and does not establish minimum device RAM.

```latex
\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figures/deployment_tradeoffs.pdf}
\caption{Complete 2.9B inference. Left: loss change relative to FP16 on 384 targets, with conditional 95\% window-bootstrap intervals. Center: active payload and median peak process working set, in decimal GB. Right: repeated-request times for three fresh processes, with medians marked; the time axis is logarithmic. Pread has a separate timing cohort and only a 64-target quality diagnostic.}
\label{fig:deployment}
\end{figure}
```

### Complete-pack normalization policy

We built a matched pair of full 2.9B packs, using grouped-U8 g32 on all
1,062 tensors or retaining 196 BF16 normalization tensors and applying the
same grouped-U8 codec to every other tensor. The preserved entries are
`ln0`, `ln1`, `ln2`, `att.ln_x` and `ln_out` weights and biases. Every
non-normalization packed tensor is byte-identical across the pair. The table
below reports selected-window NLL and the existing multi-step
pack-qualification gate.

```latex
\begin{table}[!htbp]
\centering\small
\caption{Matched complete RWKV-7 2.9B packs. Payload is decimal GB. Loss changes are relative to FP16 on the same 384 targets. The qualification probe uses three prompts and eight reference-greedy tokens; it is distinct from the text windows.}
\label{tab:packed-norm}
\begin{tabularx}{\linewidth}{@{}XrrrX@{}}
\toprule
Pack policy & Payload & $\Delta\ell$ & Gate & Repeat (16 tok.)\\
\midrule
Grouped U8 g32, all tensors & 3.687 & $+0.003198$ & Fail & Not timed\\
Grouped U8 g32, BF16 norms & 3.688 & $+0.003789$ & Pass & 15.857 s median\\
\bottomrule
\end{tabularx}
\end{table}
```

On the 27-position probe, the mixed pack passes; uniform U8 fails all three
gates.

The mixed pack scores 0.90 minimum top-10 overlap, 0.011388 maximum KL and
0.033345 maximum state relative L2; uniform U8 scores 0.50, 0.231754 and
0.222824. The thresholds are 0.8, 0.05 and 0.1, respectively. The mean NLL
difference between normalization-preserving and uniform packs
is $+0.000591$ nat per target (conditional source-stratified 95% interval
$[-0.011750, 0.012932]$). This interval crosses zero and does not establish
equivalence or a loss reduction. The saved production g32 pack has a
$+0.003755$-nat difference on the same windows. The normalization-only
policy is similar on this sample, while its payload is 802,816 bytes (0.022%)
larger than uniform U8. That overhead is small; the useful result here is
that the mixed pack passes the existing multi-step gate where uniform U8
fails. Uniform U8 was scored only diagnostically and was not given a
certificate or request timing.

Across three fresh processes, the qualified pack's repeated-request times
are 13.957, 15.857 and 25.606 seconds; peak process working set is 6.340
decimal GB. The earlier production g32 cohort recorded 12.863 seconds and
6.382 GB. Those timing cohorts were not paired, so they do not establish a
latency or memory improvement. The mixed pack is 1,572,864 bytes smaller
than the production pack because it quantizes the other small controls too.
Both configurations still require the native FP16 file in this engine. An offline scan of that 5,898,633,804-byte file counts 899 native records; together their names, tensor headers and the file header occupy just 35,404 bytes. The streaming reader traverses these descriptors and skips the tensor values. This identifies what a compact startup file would need to represent. No such replacement was used for these runs.

### Which vectors did calibration choose?

Calibration retained 51 normalization and 25 recurrent vectors at 0.1B, and 123 normalization and 73 recurrent vectors at 2.9B. Both masks kept every attention-normalization scale and bias: 24 vectors in the smaller model and 64 in the larger. The remaining slots frequently held key controls. Among the recurrent selections, 14 of 25 on 0.1B and 51 of 73 on 2.9B were the two key controls pictured in Figure~\ref{fig:calib-mask}. We reread all 402 and 1,062 serialized tensor records, respectively. Each selected record contained the original BF16 bytes; every other record matched uniform g32 exactly. Independently running the public packer from each source checkpoint with the exported name map reproduced the complete 240,226,312-byte and 3,688,271,880-byte weight files, including alignment, with identical SHA-256 digests.

```latex
\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figures/calibrated_allocation.pdf}
\caption{Vectors selected by the calibration rule at the same byte budget as preserving normalization. One column is one recurrent block. White cells are ineligible; gray cells remain U8. Input and output normalization appear in the first and last block columns.}
\label{fig:calib-mask}
\end{figure}
```

The selected tensor names hide a difference between checkpoints. Attention-normalization biases account for 90.02% of the total local sensitivity score at 0.1B but 2.07% at 2.9B. At 2.9B, the input-normalization bias and scale alone account for 95.85% (6.29% at 0.1B). The rule therefore agrees on which families to preserve without assigning them the same relative importance.

An exploratory check refit each mask on three calibration files and measured the share of squared directional derivatives it retained on the fourth. Across all eight checkpoint/file combinations, normalization retained 98.71–99.86% of this local score, calibration retained 99.74–99.98%, and the fixed control retained at most 0.71%. Omitting one file changed 2–6 of 76 slots on 0.1B and 6–22 of 196 on 2.9B. These shares measure the selector's own proxy at the dense checkpoint; they are not percentages of end-to-end loss recovered.

### Equal-budget allocation in complete packs

We retained 76 BF16 vectors per policy on 0.1B (240,226,312 aligned bytes each), and 196 per policy on 2.9B (3,688,271,880 bytes each). On 0.1B the uniform pack is also 240,226,312 bytes: existing alignment gaps absorb all 43,168 extra record bytes. On 2.9B the normalization pack's records grow by 374,752 bytes over uniform U8, and the aligned file grows by 802,816 bytes. These are weight-file sizes, excluding JSON metadata. The fixed non-normalization allocation removes more summed squared error from the stored parameters than the normalization allocation: 0.398 versus 0.350 on 0.1B, and 2.578 versus 1.297 on 2.9B. An unweighted weight-error criterion would select the non-normalization set in both cases. Prediction effects must be measured separately.

The same 576 target positions enter each condition. Table~\ref{tab:budget} gives the paired differences. Negative values favor normalization for both target loss and KL divergence. Only the 256-token NLL comparisons are primary.

```latex
\begin{table}[!htbp]
\centering\small
\caption{Equal-budget packs: normalization minus the fixed non-normalization allocation, in nats per target. The interval for NLL uses paired resampling of windows within the four fixed text files. KL is from resident FP16 to each candidate.}
\label{tab:budget}
\begin{tabular}{@{}lrrrr@{}}
\toprule
Checkpoint & Context & $\Delta$NLL & 95\% interval & $\Delta$KL \\
\midrule
0.1B & 32 & $-0.01626$ & $-0.03465, -0.00080$ & $-0.03563$ \\
0.1B & 256 & $-0.01881$ & $-0.03792, -0.00296$ & $-0.02955$ \\
2.9B & 32 & $-0.05227$ & $-0.07550, -0.03211$ & $-0.04157$ \\
2.9B & 256 & $-0.00803$ & $-0.02510, +0.01021$ & $-0.04001$ \\
\bottomrule
\end{tabular}
\end{table}
```

The primary intervals describe uncertainty among windows within these files. They do not establish an acceptable-loss tolerance on unseen tasks. At context 256 the secondary mean KL differences are $-0.02955$ on 0.1B and $-0.04001$ on 2.9B. KL measures the fidelity of the entire next-token distribution; NLL scores only the observed next token. All window-level effects, short-context results, greedy agreement, state errors and paired horizon interactions are in the evidence record.

The nested contexts clarify the 2.9B result. On the same 576 targets, normalization minus the fixed control changes from $-0.05227$ nats at 32 context tokens to $-0.00803$ at 256. The paired difference between those contrasts is $+0.04424$ nats (conditional 95% interval $[+0.02147,+0.06720]$). In contrast, the corresponding KL differences are $-0.04157$ and $-0.04001$. This secondary comparison shows why a short-context loss benefit on these files should not be carried over to longer contexts. The smaller checkpoint shows no resolved horizon interaction.

### Does calibration improve predictions at the same byte budget?


```latex
\begin{table}[!htbp]
\centering\small
\caption{Native next-token loss at 256 context tokens, nats per target. Both comparisons hold record and aligned file bytes fixed. A negative difference favors the first named policy. Intervals resample the same 12 windows within four fixed files.}
\label{tab:native-calibration}
\begin{tabular}{@{}lrrrr@{}}
\toprule
Model & Norm $-$ fixed & 95\% interval & Cal. $-$ norm & 95\% interval \\
\midrule
0.1B & $-0.01881$ & $[-0.03792, -0.00296]$ & $-0.00187$ & $[-0.00564, +0.00059]$ \\
2.9B & $-0.00803$ & $[-0.02510, +0.01021]$ & $+0.00083$ & $[+0.00017, +0.00153]$ \\
\bottomrule
\end{tabular}
\end{table}
```

At 0.1B, the conditional interval spans zero. On the perplexity scale the same primary interval corresponds to a change of -0.56% to +0.06% on these files. Calibration changes mean KL from the native FP16 reference by $-0.00020$ nats (secondary 95% interval $[-0.00029, -0.00012]$), and changes the number of reference top-one matches by +0 of 576. File-level native loss differences range from $-0.00922$ to $+0.00151$ nats per target. At 2.9B, the conditional interval favors normalization. On the perplexity scale the same primary interval corresponds to a change of +0.02% to +0.15% on these files. Calibration changes mean KL from the native FP16 reference by $-0.00004$ nats (secondary 95% interval $[-0.00006, -0.00003]$), and changes the number of reference top-one matches by +0 of 576. File-level native loss differences range from $+0.00007$ to $+0.00170$ nats per target.

### Agreement on English minimal pairs

```latex
\begin{table}[!htbp]
\centering\small
\caption{Grammatical sentence preferred, out of 256 pairs. Source uses the original checkpoint and the common FP32 evaluator. The last column counts decisions correct only with calibration / only with normalization.}
\label{tab:task-calibration}
\begin{tabular}{@{}lrrrrr@{}}
\toprule
Model & Source & Uniform & Norm & Calibrated & Cal./norm only \\
\midrule
0.1B & 248 & 245 & 248 & 248 & 0/0 \\
2.9B & 246 & 245 & 246 & 246 & 0/0 \\
\bottomrule
\end{tabular}
\end{table}
```

At 0.1B, the allocations made identical decisions on all 256 pairs. The change in mean grammatical-minus-ungrammatical sentence score is $-0.00186$ nats, with a paired interval of $[-0.00529, +0.00151]$. At 2.9B, the allocations made identical decisions on all 256 pairs. The change in mean grammatical-minus-ungrammatical sentence score is $-0.00029$ nats, with a paired interval of $[-0.00164, +0.00117]$. For a checkpoint with zero observed disagreements, resampling the empirical pairs necessarily gives a zero-width accuracy interval. Under the frozen sampling design, an exploratory exact 95% upper bound still allows 45 disagreements among the 4,000 pairs in these four paradigms. The evidence supplement derives this bound. Neither calculation tests equivalence on other language tasks.

The native and decoded evaluators agree on 32 of 32 checked preferences; the maximum absolute difference in a sentence margin is 0.0347 nats. The probe uses one pair per paradigm, policy and model. It checks the two implementations on these inputs only.

## Discussion and limitations

For the tested U8 codec, preserving normalization costs little payload and allows a complete pack to pass the fixed multi-step gate that rejects uniform U8. On the six selected text windows it does not reduce mean NLL relative to uniform U8; the conditional interval spans zero. Its NLL is close to the existing native-safe g32 result, which keeps all small non-matrix controls dense. The separate dense-upload intervention still shows a large normalization effect when only controls are quantized and the matrices remain fixed. Bias preservation remains more effective than scale preservation at equal bytes in the separate dense component study. In the complete 0.1B packs at context 256, preserving normalization raises top-one agreement with FP16 from 88.4% to 96.5%, although the comparison policy removes more squared weight error. Nine of 12 windows favor normalization; leaving any one file out gives mean differences from $-0.02177$ to $-0.01346$ nats. This distinguishes fidelity to the model's predictions from fidelity to its stored weight values.

For deployment, the main lesson is to measure the whole request. The g32 pack saves payload bytes and tracks FP16 closely, yet its mmap execution is slower and uses nearly as much process memory. Pread reduces working set at a large time cost. Those differences matter to an application choosing between memory use, response time and prediction fidelity.

The supplemental studies also show why reuse needs measurement. Decoding once wins for LUT2 at four tested uses, while two U8 matrices show no win through 32. A benefit-per-byte retention heuristic sometimes loses even with an accurate reuse forecast. Exact state restoration works in the recorded continuation checks, but longer delta chains add restore time with little storage saving. Appendix B reports these results.

The evaluation uses one CPU host and a shared evaluator. The first complete-pack study reuses six windows from the deployment study, whose scores were known. The equal-budget study uses four different files, but its twelve continuations are drawn by the same team for the same two related checkpoints. A single fixed draw of non-normalization vectors cannot characterize the distribution of alternative allocations. The certificate covers only three prompts and eight teacher-forced generation steps per prompt. The text windows are a small sample from familiar files, with unknown training overlap. Resampling them cannot establish quality across tasks or checkpoints. The request-time comparison to the earlier production-pack cohort is unpaired and descriptive. We verified metadata-plan parity on two packs; only the 2.9B test physically removed the original planning file. The single timing pair does not establish a startup-latency improvement. The precision treatments, complete-pack execution and batching experiments remain separate comparisons; their gains cannot be multiplied into a single speedup.

A next precision study should cover several budgets, more diverse tasks and a second architecture, with task-specific acceptance margins set before scoring. The present calibration covers 128 literary targets, and the agreement benchmark samples just four English paradigms. The native cap study validates commit feasibility for one short FIFO trace per cell. The HTTP comparisons use one arrival sequence; an independent host, a broader arrival mix and a worker-pool comparison at matched total CPU would test transfer. The storage control verifies device reads during native generation, but does not isolate SSD latency, controller caching, energy or thermal effects. A private commit cap does not constrain all resident pages.

## Conclusion


This paper evaluates three ways the engine changes deployment. On fixed concurrent sessions, a layer-outer schedule reduced median four-session completion time by 3.52-fold and logical provider work by 75%, with exact token and inspected-state parity. In independent HTTP serving, four workers improved aggregate throughput 1.73-fold at four simultaneous requests but used about 3 GB more worker RSS than one worker; there was no gain for a single request. For one 2.9B packed checkpoint, a pack-bound metadata plan removed a 5.90 GB native-file dependency at deployment, ran while that file was absent, and matched the full-checkpoint path at the token, logit and recurrent-state levels. Together these measurements make a deployment case based on explicit work, memory and artifact requirements rather than a claim that the engine is broadly adopted or universally faster.

The precision study supplies a separate quality decision. For observed-token loss, normalization has a small advantage at 2.9B and the 0.1B comparison is unresolved. For fidelity to native FP16, calibration reduces mean distribution divergence and terminal-state error at both sizes. Neither allocation changes a sampled grammatical decision relative to the other. These results concern two related RWKV-7 checkpoints, one budget per model and a small fixed task sample. They support a reproducible engineering case study, not a general quantization rule. Independent hosts, arrival-driven serving, additional packs and a harder held-out task sample are the next evidence needed for broader claims.

<!-- appendices -->

## Additional precision analysis

### Codec and intervention definition

For a group with minimum $a$, maximum $b$ and value $x$, the U8 codec uses

```latex
\begin{equation}
q=\operatorname{clip}_{[0,255]}\!\left(\operatorname{rint}\frac{255(x-a)}{b-a}\right),
\qquad \hat{x}=a+\frac{q(b-a)}{255}.
\end{equation}
```

It stores FP32 extrema, uses a unit-span fallback for near-constant groups and pads a partial group by repeating the final value. A native target with $n_i$ source elements requires $8+n_i+8\lceil n_i/128\rceil$ encoded bytes before container alignment. Preservation replaces the corresponding quantized bytes with native stored values. The all-U8 and preserved totals are 5,776,936 and 5,943,288 bytes on 0.1B, and 101,584,024 and 103,041,352 on 2.9B.

For a fixed normalized input $u(z)$, perturbing affine parameters gives $\delta y=\delta\gamma\odot u(z)+\delta\beta$. This motivates separate scale and bias interventions. It does not explain the measured loss differences or establish a recurrent stability bound, since later activations also change. Attention normalization denotes `att.ln_x`; block normalization denotes `ln0`, `ln1` and `ln2`.

### Development and source sensitivity

The original 0.1B inventory contains 5,435,136 control source elements, including 56,832 normalization elements. Quantizing one family at a time with LUT2 identifies normalization as the most sensitive of six families. Six development prompts give 390 reference-trace positions. The subsequent endpoint and midpoint pilots each use eight windows from WikiText-2 and PTB test files, with 32 context and 128 target tokens. These pilots motivated the preservation policy.

Preserving normalization under group-128 U8 changes mean loss by $-0.1649$ nats on endpoint windows and $-0.1964$ on midpoint windows, relative to all-U8. The conditional intervals are $[-0.1996,-0.1305]$ and $[-0.2856,-0.1050]$. All eight endpoint windows and seven of eight midpoint windows favor preservation. Some endpoint treatments were selected after inspecting the primary results. The midpoint windows test different positions in the same files. Figure 6 shows the window effects; Figure 7 compares the paired policy changes.

```latex
\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figures/control_precision.pdf}
\caption{Original 0.1B precision pilots. Left: loss change relative to the native reference, with conditional 95\% window-bootstrap intervals. Right: normalization preservation minus all-U8 in each midpoint window. One window reverses the aggregate direction. WT denotes WikiText-2; PTB denotes Penn Treebank.}
\label{fig:precision-pilots}
\end{figure}

\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figures/precision_contrasts.pdf}
\caption{Paired contrasts in the endpoint and midpoint pilots. Preserving normalization consistently lowers aggregate loss. Refining the remaining groups from 128 to 32 has a smaller effect with opposite signs between pilots. Bars show conditional 95\% window-bootstrap intervals.}
\label{fig:precision-contrasts}
\end{figure}
```

In the October follow-up, resampling within each source gives intervals $[-0.250806,-0.157796]$ on 0.1B and $[-1.140087,-0.800298]$ on 2.9B. Omitting one source leaves paired means between $-0.209575$ and $-0.196738$, and between $-1.207820$ and $-0.838369$, respectively. Both checks retain the selected checkpoints and source files.

The November component experiment changes both window positions and lengths. Its larger effect therefore cannot be attributed to context length alone. Resampling within sources gives a full-preservation interval of $[-0.362290,-0.260201]$. Four consecutive 128-target segments each favor preservation, with aggregate contrasts between $-0.349580$ and $-0.272030$ nats. These segments share recurrent trajectories and are not independent replications. FP16 rounding changes source values by at most $2.99\times10^{-8}$; BF16 restoration leaves them unchanged.

```latex
\FloatBarrier
```

## Supplemental systems results

### Verifying a storage-active read control

We replayed 32 aligned 4 MiB spans from the 2.9B pack and warmed them before each run. All three mmap, persistent offset-read, and reopen-per-span replays returned the same byte digest as a Windows unbuffered control. Device-wide NVMe counters reported up to 102,400 bytes during the buffered replays, versus 134,217,728 to 134,234,112 bytes for the unbuffered control. Reopening a file is therefore insufficient to force the 128 MiB transfer to the device in this setting. The [read-control evidence](../evidence/2026-11-25-disk-cache-probe/README.md) includes idle measurements and raw counters. This is a pack-span experiment; it does not establish physical storage use during generation.

The generation control uses the production grouped-U8 2.9B pack, its pack-bound native plan, and the packed vocabulary head. Both arms use the same aligned Windows reader, including the same request alignment, 4 MiB scratch size and copying. One arm opens the file with `FILE_FLAG_NO_BUFFERING` to bypass the Windows file cache. The reader matched the bytes of 47 test spans and one tensor subrange in both arms, including misalignment and a partial final sector. We warm the complete pack via ordinary sequential reads and make one short generation with the arm's reader in each fresh process. We record a three-second idle interval, then measure a separate five-token greedy request end to end. For each of three pairs we retain token IDs, logical provider bytes, aligned ReadFile byte totals, and device-wide raw `PhysicalDisk` read counters. Request times cannot isolate SSD service time; reads by unrelated processes on the same device are included.

All six runs produced the same five token IDs. Each delivered exactly 19,621,773,312 logical provider bytes in 4,800 aligned ReadFile calls, which returned 19,622,363,136 bytes including alignment. Buffered runs registered 2.53--20.02 MB of device reads; unbuffered runs registered 19.624--19.660 GB. Each unbuffered run measured within 0.2% of the aligned bytes returned. Idle-window read totals ranged from zero to 2.19 MB. The median generation times were 33.70 s buffered and 38.10 s unbuffered; unbuffered was faster in one pair and slower in two. The claim is about verified device traffic with unchanged model work and outputs on one request, with no claim of a general latency penalty or SSD bottleneck. See the [raw generation evidence and audit](../evidence/2026-11-25-generation-io-v2/README.md).

### Decode reuse and retention

A warm matrix study compares packed execution with decoding once and reusing dense products. It uses three actual matrices with group size 128, at 1, 2, 4, 8, 16 and 32 uses. We check output parity and record 11 alternating samples, with two sequences per sample. Decoding once includes its setup cost and retains four FP32 bytes per element. LUT2 first wins at four tested uses on all three matrices. U8 first wins at 32 on the attention key matrix and does not win through 32 on either feed-forward matrix.

For $k$ uses, the serial costs are $kP$ and $D+kG$, where $D$ is decoding cost and $P$ and $G$ are packed and dense product costs. Retention is faster only if $P>G$ and $k>D/(P-G)$, with enough memory and no eviction. The experiment measures crossovers at the tested reuse counts. It does not measure complete inference or physical storage.

A separate retention replay uses measured costs, three differently sized matrices, 432 policy replays and an enumerated oracle. Even with an accurate reuse forecast, benefit-per-byte selection loses to highest-stall in eight of 24 heterogeneous LUT2 comparisons, ties in 14 and wins in two. U8 ties in all 24. The planner remains advisory. We have not evaluated it as a runtime policy under a matched process-memory cap.

### Reusing system instructions in native prefill

Tokenizing an instruction and its suffix separately can change the request when the tokenizer merges across their boundary. The legacy native cache also supplied token zero for an empty suffix. In seven deliberately selected boundary cases, the legacy path changed six token sequences; this is a regression diagnostic, not an estimate of frequency. The new path tokenizes the complete request, identifies the common leading IDs with the separately encoded instruction, and reserves at least one real token to score. A warm request restores the recurrent state at that cut and still loads the layers to evaluate its suffix.

The first corrected cold path ran separate prefix and suffix sweeps. The deployed implementation instead saves each layer's state at the cut while its weights are already available, finishes that layer's suffix, and then moves to the next layer. Only the last input needs a vocabulary projection. In fixed-order Windows replays of a 0.1B BF16 pack and a 2.9B grouped-U8 pack, both implementations matched uncached generated IDs, final logits and recurrent state in every checked contrast, including a prefix-only request and a boundary with no reusable IDs. Two-pass cold creation added 181,397,504 logical provider bytes per case at 0.1B and approximately 3.27 GB at 2.9B. The deployed path added zero bytes in all four paired cold comparisons. This checks logical provider work with an in-memory cache; it does not measure device traffic or disk-backed cache persistence. A 2.9B cache entry holds 20.625 MiB of recurrent state before transient copies and metadata. See the [protocols, raw rows and audit](../evidence/2026-11-25-native-prefix-single-sweep/README.md).

A separate timing study uses two questions with 88 and 92 input IDs, reusing 80 leading IDs, and generates two tokens per request. A fresh process warms up and primes its reusable memory entry using the other question before each round. Disabled, cold and warm arms are balanced by order position. Across six 0.1B rounds, median first-token time was 8.41 s disabled, 9.01 s cold and 1.44 s warm. Across three 2.9B rounds, the corresponding medians were 50.99, 48.59 and 5.14 s. Median paired disabled-to-warm ratios were 5.93 (range 4.84--6.77) and 9.64 (7.53--9.97). All requests matched the uncached outputs exactly by question. Cold requests used the same logical provider bytes as disabled requests; the measured cold latency varied. The timing excludes the deliberate priming request and startup and concerns a long repeated instruction on one host. Warm requests still execute a suffix weight sweep. The [timing evidence](../evidence/2026-11-25-native-prefix-timing/README.md) preserves every round.

### Saved-state continuation

Thirty recorded checks compare restored continuation with reference tokens, final logits and final-state bytes, including disk-only restores and fresh uninterrupted prefixes. All match exactly. Raw recurrent-state payloads are 2,433,024 bytes for the tested 0.1B model and 21,626,880 bytes in the 2.9B quality records, excluding execution buffers, saved logits and metadata.

The state store reconstructs exact XOR deltas from full checkpoints. At checkpoint intervals 1, 4 and 8, median restoration takes approximately 12.1, 170.3 and 413.4 ms. The deeper chains save little storage on these traces. Correct continuation requires recording whether the final output token is pending. The checks do not cover crash consistency, concurrent writers or continuation of every session through the current public batch API.

### Equal-byte LUT layouts and earlier batching

Three LUT layouts cover 72 block matrices. Each uses 244,150,848 logical model bytes with other tensors dense, spending 32 index bytes and 16 metadata bytes per 128 selected weights. Sparse FP16 residual repairs lower loss relative to the uncorrected FP32-centroid layout in every window of two eight-window pilots. The midpoint contrast is $-4.8815$ nats, with interval $[-5.1838,-4.5264]$. Loss still exceeds native by 2.8008 nats, so these repairs are insufficient for deployment.

The earlier eight-token shared-session study uses the same API and five alternating pairs. Singleton/shared medians are 4.404/4.495 seconds at one session, 8.227/4.119 at two, and 16.493/4.658 at four. It checks decoded text. In the main 16-token study, paired-ratio ranges are 0.529 to 1.193, 1.848 to 2.125, and 3.048 to 3.651. The wide range at one session makes its small median difference difficult to interpret. The supplemental figure retains the earlier systems plots.

```latex
\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figures/supporting_evidence.pdf}
\caption{Earlier systems measurements. Upper left: completion ratio for the eight-token shared-session study. Upper right: state restore times; p95 is descriptive for the small mixture of warm restores. Lower left: one-use packed GEMV time divided by decode plus dense GEMV time for matrices in blocks 0, 5 and 11. Lower right: benefit-per-byte outcomes against highest-stall under accurate LUT2 and U8 reuse forecasts, with 24 comparisons per codec. Each panel has its own units and workload.}
\label{fig:supporting-evidence}
\end{figure}
```

```latex
\FloatBarrier
```

## Reproducibility and evidence locations

The evidence-location table lists the records under `papers/research_2026/`. `REPRODUCE.md` gives input identities and native commands; `PRACTICAL_CLAIMS.md` links derived claims to source records. Hashes identify dataset windows and checkpoints. Later runs include recorded local source changes, so the commit alone is insufficient to identify an experiment.

```latex
\begin{table}[!htbp]
\centering\small
\caption{Evidence locations relative to the manuscript directory. Each contains the relevant protocols and recorded outputs.}
\label{tab:evidence}
\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}p{0.32\linewidth}X@{}}
\toprule
Result & Location\\
\midrule
Control precision & \path{evidence/2026-10-30/}\\
Components and sensitivity & \path{evidence/2026-11-12/}\\
Executed 2.9B configurations & \path{evidence/2026-11-12-practical/}\\
Complete-pack normalization & \path{evidence/2026-11-24-packed-norm/}\\
Equal-budget allocations & \path{evidence/2026-11-24-matched-budget/}\\
Calibrated allocation and task & \path{evidence/2026-11-24-calibrated-allocation/}\\
Native header counts & \path{evidence/2026-11-24-native-inventory/}\\
Stored-vector errors & \path{evidence/2026-11-24-budget-weight-error/}\\
Pread diagnostic and deviation & \path{evidence/2026-11-12-practical-pread/}\\
Pread complete requests & \path{evidence/2026-11-12-practical-pread-timing/}\\
Every-session correctness & \path{evidence/2026-11-12-shared-parity/}\\
Same-process HTTP control & \path{evidence/2026-11-25-http-queue-control/}\\
Device reads during generation & \path{evidence/2026-11-25-generation-io-v2/}\\
Native prefix reuse & \path{evidence/2026-11-25-native-prefix-single-sweep/}\\
Historical systems studies & Recorded artifact described in \path{REPRODUCE.md}\\
\bottomrule
\end{tabularx}
\end{table}
```

The October precision bootstrap uses seed 20261030; November component resampling uses 20261112; deployed-pack resampling uses 2026111201; complete-pack normalization resampling uses 20261124. Equal-budget resampling uses 2026112419 and resamples within each of the four files by design. Each uses 5,000 resamples and percentile endpoints. Source-stratified intervals are supplemental analyses. Original and component native thread counts are one with OMP/MKL counts four; the deployment study uses four native threads and one PyTorch inter-op thread.

The original engine revision is `8ded4aa7f491843831dd750d1592cdcb5859aa38`. October and November follow-ups record HEADs `97bd13cab7a8b30ec6a497949566b3350d15c042` and `e7153ab61455efcade1e97cd4e2958b19271bfc5`, with dirty-tree status and source hashes. The earlier deployment protocol identifies the engine Python tree, native binding, DLL, pack and model inputs. The first complete-pack protocol independently binds its runner and engine code, native library, checkpoint, both pack artifacts and saved windows. Both pack qualities are recorded; only the pack passing the unchanged gate received a certificate and request timings. The equal-budget protocol separately binds the two checkpoints, six packs and 12 windows. The record guide describes reconstruction of all paired contrasts from saved scores. The native-container inventory is an offline format audit.

Saved-record analysis validates target and window pairing, recomputes loss means and intervals, and checks timing summaries. Run the following from the repository root with NumPy installed and a new output directory:

```text
python papers/research_2026/experiments/audit_practical_claims.py --output-dir tmp/practical-audit-new
```

This command repeats both deployment analyses and the derived claim capture. `experiments/reproduce_normalization.py` separately reruns or reanalyzes the component study. The original artifact's `analyze_evidence.py` covers the historical systems records. `build_manuscript_figures.py` draws the later figures and paired pilot contrasts from saved analyses. Weights, full dataset files and state snapshots remain local inputs; native reruns need the identified model assets and library.

Earlier storage-layout, thermal, speculative-scheduling, resilience and BlockPack notes remain design proposals. Their assigned scenario tables are excluded from the measured results in this paper. `papers/README.md` records their status, including the withdrawn Windows BlockPack replication.

The manuscript and author-created figures retain their CC BY 4.0 notice. Evidence rights are stated in `LICENSE-evidence.txt`; software and third-party inputs retain their separate terms.
