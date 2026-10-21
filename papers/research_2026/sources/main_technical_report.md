# Memory-conscious recurrent inference: Six mechanisms, evidence, and limits

## Abstract

This report organizes six research studies around a common engineering problem: running recurrent language models when model weights, working memory, and request concurrency compete for limited resources. The project combines grouped weight formats, layer streaming, packed matrix execution, session batching, recurrent-state snapshots, and request-aware retention. We summarize the implementation questions and the evidence collected for each mechanism. The strongest result is a controlled study of numerical precision in recurrent control tensors. In two sets of selected windows from the same two public test files, coarse quantization of all controls increases next-token loss; retaining dense normalization reduces that measured change. A fixed-budget two-bit lookup-table layout with sparse repairs improves on its uncorrected counterpart, but still incurs a large loss penalty. The other studies measure local CPU execution, batching, exact continuation, and a cost-based retention planner. These results establish bounded behaviors of one implementation on one checkpoint and host. They do not establish broad model equivalence, general performance gains, or priority over prior art. The report states what is measured, what remains conjectural, and what evidence would be needed for a stronger claim.

**Keywords:** recurrent language models; RWKV; model quantization; lookup tables; CPU inference; streaming; state persistence; memory management

## 1. Scope and central question

The SSD-RWKV engine explores how a recurrent model can execute when storing every weight and every live state tensor in memory is undesirable. Its current design includes resident execution, layer-at-a-time reads, bounded decoded caches, compact grouped representations, native packed kernels, and state save/restore paths. Some features are part of the engine; others are prototypes or experimental policies. Their presence in code is not, by itself, evidence of novelty or usefulness.

This report treats the project as a research program rather than a single new algorithm. The common question is whether a runtime can choose where to spend bytes and compute across model representation, tensor role, execution reuse, concurrent sessions, saved state, and request lifetime. Six studies measure one part of that question each. Their results share one small RWKV-7 checkpoint and one CPU host, so the studies should not be read as six independent demonstrations of general effectiveness.

The public repository documentation describes a broader runtime than the six experiments evaluate. In particular, layer streaming, packed execution, cache tiers, and grouped formats are implementation mechanisms. The scientific claims in this report are restricted to the local measurements summarized below. The related-work review was targeted and is not a complete prior-art search.

## 2. Mechanism map

| Mechanism | Runtime decision | Evidence in this study | Main unresolved question |
| --- | --- | --- | --- |
| Tensor-role precision | Which recurrent controls stay dense when large matrices are compressed? | Family ablations and two selected-window text pilots | Does the pattern hold across checkpoints, corpora, and calibrated methods? |
| Fixed-budget LUT metadata | Spend equal metadata bytes on larger codebooks, smaller groups, or residual repairs? | Equal-byte layouts, random-input tensor error, full-model loss | Can calibration close the remaining quality gap? |
| Packed execution and reuse | Decode once and retain a dense matrix, or repeatedly compute from packed data? | CPU timing on three real matrices, six reuse counts | Does the crossover persist in complete inference under RAM and I/O pressure? |
| Shared-layer sessions | Process several recurrent sessions during one layer sweep? | Same-API paired batching with exact text output | How do arrivals, unequal lengths, tail latency, and fairness change the result? |
| State continuation and delta storage | Save full states or store exact deltas along a reusable prefix chain? | Bitwise continuation checks, restore and storage measurements | How does this behave under branching workloads, crashes, and long delta chains? |
| Lifetime-aware promotion | Retain decoded weights only when expected future reuse repays decoding cost? | Measured-cost replay, matrix-level oracle, small GEMV scenarios | Does a live whole-engine policy improve end-to-end latency at equal RAM? |

The mechanisms occupy different points in one execution path. A compact record is read from storage, decoded or consumed by a packed kernel, and used to update recurrent state. The runtime can retain the decoded matrix for later requests or process several sessions before moving to the next layer. It can also store a session state for exact continuation. A retention policy decides whether a decoded copy is worth its memory. No single experiment evaluates this whole path at once.

## 3. Six studies

### 3.1 Precision in recurrent controls

The first study changes one tensor family at a time while every large matrix remains unchanged. It measures normalization, time-mixing, decay, adaptation, value-mixing, and output-gating tensors in a 0.1B RWKV-7 checkpoint. Across six fixed development prompts and 64 reference-generated transitions, normalization is the most sensitive tested family under the two-bit, group-128 treatment. Its maximum candidate-to-reference KL is 24.687. Adaptation and output gating also show large deviations. These are family-level ablations; they do not identify one causal parameter within each group.

The text evaluation uses four 32-context, 128-target windows from each of two public files. In the first pilot, U8 group-128 quantization of all controls changes mean next-token loss by +0.1628 nats. A midpoint-window re-evaluation on the same files changes it by +0.1998 nats. Keeping normalization dense changes the corresponding measurements to -0.0021 and +0.0034 nats. The second result's conditional window-bootstrap interval is [+0.0002, +0.0066]. It is a small measured change, not proof of equivalence. Both pilots use eight selected windows on one checkpoint; training-data overlap is unknown.

The defensible contribution is an implementation-specific sensitivity result: in this checkpoint and grouping, preserving normalization precision removes most of the observed coarse-control loss penalty. RWKVQuant and quantization work for state-space models already establish that recurrent models can have nonuniform sensitivity [1-3]. This study does not establish a new general quantization method.

### 3.2 Fixed-budget LUT metadata

The second study compares three two-bit layouts with the same logical storage budget: FP32 centroids for groups of 128, FP16 centroids for groups of 64, and FP16 centroids plus two sparse residual repairs for groups of 128. Each uses 244,150,848 logical model bytes when applied to the selected 72 large block matrices and combined with unchanged dense tensors. In a separate sample of three matrices and 32 random inputs per matrix, the repair layout lowers weight RMSE by 12.0% relative to FP32 group-128 centroids.

The model-level test gives the more important boundary. The repair layout adds +2.977 nats per target in the first text pilot and +2.801 in midpoint windows from the same files. It improves on the uncorrected FP32 group-128 LUT in all eight windows of each pilot, but remains far from native quality. This is evidence that local residual metadata can help a specific codec at fixed size. It is not evidence that the compressed model is usable. A calibrated comparison at matched total bytes remains necessary. AQLM, SpQR, SqueezeLLM, and RWKVQuant cover closely related codebook or sparse-correction ideas [1, 4-6].

### 3.3 Packed execution and decode reuse

The third study separates decompression time from matrix-vector execution. It compares current decoders with retained reference paths, packed GEMV with decode-then-GEMV, and decode-once dense reuse with repeated packed execution. The initial experiment covers 18 matrix, codec, and group-size settings. A follow-up tests reuse counts of 1, 2, 4, 8, 16, and 32 for three real matrices.

For LUT2, decode-once dense reuse first has a lower measured median at four uses for all three matrices. For U8, the first tested win is 32 uses for the attention-key matrix and does not occur through 32 uses for the two tested FFN matrices. These are discrete observations from warm in-memory sequences, not exact analytic crossover points. The dense path consumes a full FP32 copy; the packed path has a compute cost. A runtime could use this tradeoff, but the current study does not show an end-to-end speedup under an actual SSD, RAM cap, or concurrent workload.

### 3.4 Shared-layer session execution

The fourth study tests layer-outer, session-inner execution: several session states consume the same layer weights before the runtime advances to another layer. It compares repeated singleton calls against a shared call through the same batch API. All paired outputs match as decoded text. The median total-call ratio is about 1.997x for two sessions and 3.541x for four sessions, favoring the shared call in this setup. A one-session comparison is near parity, which shows that the API path and call structure matter.

The result supports reduced repeated layer work in this local setting. It does not establish per-user latency improvements or request-throughput behavior under arrivals, unequal sequence lengths, SSD contention, or scheduler fairness. Weight-stationary execution and batching are established systems ideas; the project-specific question is their behavior through this engine's recurrent-session API [7, 8].

### 3.5 Exact recurrent-state continuation

The fifth study saves and restores recurrent states and checks the next generated continuation. Across 30 comparisons, generated tokens, final logits, and final state bytes match bit for bit. The checks include fresh prefixes, branches, and disk-only restores. A content-addressed delta DAG stores repeated states once and represents some later states relative to earlier states. Longer chains reduce storage but raise restore time.

Across checkpoint intervals 1, 4, and 8, the measured median restore times are 12.1, 170.3, and 413.4 ms. The interval-8 chain reaches depth seven. These measurements expose a real storage/restore tradeoff. The sample mixes selected identities and restore depths, so its p95 is descriptive rather than a production tail estimate. It also does not test crash consistency, concurrent writes, eviction under pressure, or request-level cache hits. Existing snapshot and prefix-cache systems make broad novelty claims inappropriate [8, 9].

### 3.6 Lifetime-aware promotion

The sixth study asks whether decoding a packed matrix into resident memory is worthwhile for the expected remaining uses. The planner estimates net benefit as expected future savings minus one-time promotion cost, rejects nonpositive candidates, and applies a byte cap. It tests benefit-per-byte against highest-stall and LRU-order policies. The first replay uses 12 equal-size layers and an exhaustive subset oracle. A follow-up uses three differently sized real matrices, advisory matrix-level planning, and concrete repeated-GEMV scenarios.

With heterogeneous LUT2 matrices and accurate reuse forecasts, benefit-per-byte loses to highest-stall in 8 of 24 modeled cases; the maximum oracle gap is 131.421 ms. This counters an easy claim that normalizing by bytes is always better. The replay does not execute live layer promotion in the engine, and its modeled savings omit full request behavior. Cost-aware cache admission is prior work, so the useful result here is a boundary case for this planner, not a new general cache policy [9, 10].

## 4. Shared evaluation design and limits

The experiments use the repository at commit `8ded4aa7f491843831dd750d1592cdcb5859aa38`, a local 0.1B RWKV-7 checkpoint, Windows 11, an Intel Core Ultra 7 258V, Python 3.14.3, and PyTorch 2.13.0+cpu. The reported thread settings are OMP/MKL/RWKV = 4/4/1. The two text pilots score 1,024 targets each across eight selected windows, with a 32-token context and state reset at each window. The midpoint rule was specified before the new candidate results were examined.

Each pilot reports paired candidate loss relative to dense native FP16 and resamples the eight windows. Those intervals describe sensitivity to this selected set. They do not establish a population interval. The second pilot uses the same two files at different window locations; it is not an independent corpus replication. The checkpoint's training overlap with those files is unknown. Neither pilot is standard whole-corpus perplexity.

The runtime experiments also have narrow scopes. CPU codec timings use warm in-memory payloads. Batch timings use one loaded engine and do not model cold storage. State restore timings reflect specific saved states and chain depths. Promotion replay uses local measured costs and a small oracle, not a live end-to-end service. No study spans several checkpoints, hardware platforms, or a production request distribution.

## 5. What is and is not new

The project brings together model streaming, grouped codecs, packed CPU execution, shared recurrent sweeps, exact state persistence, and cost-aware residency. That integration may be useful engineering. The six studies measure particular behaviors of the integrated code. Neither fact implies that the underlying mechanisms are new in the field.

The clearest paper-shaped finding is the interaction between tensor role and precision in one recurrent checkpoint. The equal-byte LUT study is potentially useful as a negative result, but its large remaining loss penalty limits a deployment claim. The CPU reuse, batching, exact-state, and promotion studies are best presented as implementation evaluations until they are compared against stronger systems baselines and broader workloads. A novelty claim would require a focused prior-art search for the specific algorithm or system combination, not a search for matching names alone.

These results also do not, by themselves, make a strong patent case. Most are measurements of known classes of mechanism, and several experimental proposals do not beat a simple baseline. A patent would need a concrete, useful, non-obvious implementation with a defensible claim boundary and commercial value. A technical preprint or public repository is more proportionate for establishing a timestamp and demonstrating research ability. Publication can also affect later patent options, so protection questions should be resolved before public release if there is a specific commercialization plan.

## 6. Reproduction and artifact status

The complete local study archive contains experiment programs, raw JSON records, environment notes, hashes, and the exact evaluation commands. It remains separate from the public engine repository. This manuscript therefore records the experimental design and source revision, but it is not yet accompanied by an artifact-complete public reproduction bundle. The full archive should be reviewed for licenses and private files before depositing it. The checkpoint itself is not redistributed here; the recorded archive identifies it by hash.

The engine source was not changed for these experiments. The paper package contains the manuscript sources and PDFs only. Before external peer review, publish a versioned research archive with scripts, raw evidence, corpus acquisition/tokenization notes, model access and hash, build instructions, and a short clean-machine reproduction check. Any results that cannot be rerun should be labeled as historical measurements rather than described as reproducible experiments.

## 7. Conclusion

This project has enough substance for a careful technical report and a plausible early-stage empirical paper. The strongest claim is narrow: on one RWKV-7 checkpoint, coarse quantization of recurrent controls raised loss on selected windows, and retaining dense normalization removed most of the measured increase in a same-file midpoint replication. The repair LUT improved on an equal-size baseline but did not recover model quality. The systems studies reveal tradeoffs and failure cases, not a new universal runtime policy.

That is useful research material. It should be presented as a measured case study, with the limitations beside the results. The next scientific step is independent evaluation across checkpoints and text, followed by stronger baselines and a public artifact archive.

## References

1. Xu et al. “RWKVQuant: Quantizing the RWKV Family with Proxy Guided Hybrid of Scalar and Vector Quantization.” arXiv:2505.03803, 2025. <https://arxiv.org/abs/2505.03803>
2. Chiang et al. “Quamba: A Post-Training Quantization Recipe for Selective State Space Models.” arXiv:2410.13229, 2024. <https://arxiv.org/abs/2410.13229>
3. Chiang et al. “Quamba2: A Robust and Scalable Post-training Quantization Framework for Selective State Space Models.” arXiv:2503.22879, 2025. <https://arxiv.org/abs/2503.22879>
4. Egiazarian et al. “Extreme Compression of Large Language Models via Additive Quantization.” arXiv:2401.06118, 2024. <https://arxiv.org/abs/2401.06118>
5. Dettmers et al. “SpQR: A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression.” arXiv:2306.03078, 2023. <https://arxiv.org/abs/2306.03078>
6. Kim et al. “SqueezeLLM: Dense-and-Sparse Quantization.” arXiv:2306.07629, 2023. <https://arxiv.org/abs/2306.07629>
7. Kwon et al. “Efficient Memory Management for Large Language Model Serving with PagedAttention.” arXiv:2309.06180, 2023. <https://arxiv.org/abs/2309.06180>
8. Sheng et al. “FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU.” arXiv:2303.06865, 2023. <https://arxiv.org/abs/2303.06865>
9. Pan et al. “Marconi: Prefix Caching for the Era of Hybrid LLMs.” arXiv:2411.19379, 2024. <https://arxiv.org/abs/2411.19379>
10. SSD-RWKV Engine, project documentation at revision `8ded4aa`, October 2026.
