# Peer review of the SSD-RWKV paper set

Review date: 27 October 2026

## Overall assessment

The normalization-preservation experiment is the strongest research result in this set. Its recorded losses and paired bootstrap intervals reproduce from the released per-target records. The evidence supports a narrow statement about one checkpoint and the selected text windows. It does not yet support a general quantization method or an inference-efficiency claim.

The technical report is useful as a record of the implementation and local experiments, but its summary figure contains two substantive errors. The historical papers remain concept notes. BlockPack has both a confirmed Windows benchmark defect and an unresolved question about preserving the original multi-head lookup semantics. These findings should be addressed before submission.

The recommendations below assume a conventional full research paper review. A technical report or short experimental note has a different contribution threshold.

| Manuscript | Recommendation | Main reason |
| --- | --- | --- |
| Preserving normalization precision in RWKV-7 control quantization | Major revision; promising short experimental note | The local intervention is supported, but breadth, mechanism and comparative contribution are limited |
| SSD-RWKV technical report | Major revision; suitable as a technical report after corrections | Two incorrect summary panels; no joint evaluation of the proposed system |
| BlockPack | Reject in its current form | Invalid Windows transfer measurements and no demonstrated packing construction for the original lookup semantics |
| Paper 1, recurrent-state streaming foundation | Reject as a full research paper | The Transformer comparison assumes an unnecessarily poor I/O layout, and storage calibration is not established |
| Paper 2, compression and thermal behavior | Reject as a full research paper | Conditional arithmetic replaces a specified codec and workload model; one thermal value is wrong |
| Paper 3, scheduling and prefetch | Reject as a full research paper | Accepted-token counts and predictor accuracy are inputs; the proposed predictor and composed schedule are not evaluated |
| Paper 4, resilient model arrays | Reject as a full research paper | Recovery times and update costs are largely assumed; the companion script does not derive the recovery claims |

These judgments concern the manuscripts' current evidence. They do not imply that the engine or all proposed mechanisms are incorrect.

## Scope and checks performed

I reviewed the two current release manuscripts and the five historical PDFs directly under `papers/`, 59 PDF pages in total. I read their editable sources, inspected the existing page contact sheets, and inspected the report's summary figure, the compression paper's sensitivity discussion and the BlockPack replication table at page resolution. Superseded copies were excluded.

The audit also inspected the numerical evaluator, timing and analysis scripts, raw JSON evidence, benchmark CSVs and release packages. It ran the released evidence-only analysis into a new review directory, checked release hashes and archive integrity, and performed a small file-read diagnostic on existing benchmark files. The diagnostic ran on Windows with Python 3.12.14 and was also confirmed with the recorded Python version, 3.14.3.

No native model experiment, new performance benchmark or engine test suite was run. No manuscript or engine file was edited. This audit does not establish clean-machine reproduction of the original inference measurements.

Supporting audit records are in [the review directory](<C:/Users/Kaboom/Desktop/SSD mamba/papers/review_2026-10-27>) and [audit_checks.json](<C:/Users/Kaboom/Desktop/SSD mamba/papers/review_2026-10-27/audit_checks.json>).

## Confirmed errors requiring correction

### BP1. Windows text-mode reads invalidate the new BlockPack byte and latency results

Severity: blocking for BlockPack's three-seed replication. Confidence: high.

[FileRegion opens the binary payload with only os.O_RDONLY](<C:/Users/Kaboom/Desktop/SSD mamba/papers/blockpack_benchmark.py:147>). On this Windows runtime that enables text translation. A binary byte with value `0x1A` can terminate the read early. The code accepts the short result and counts the call as a completed lookup.

The diagnostic used the existing `tmp_blockpack_audit` files. The only change between the two reads was adding `os.O_BINARY`.

| Existing file | Requested bytes | With O_RDONLY | With O_RDONLY and O_BINARY | First raw 0x1A offset |
| --- | ---: | ---: | ---: | ---: |
| cold_head_0.bin | 128 | 82 | 128 | 82 |
| blockpack_cold.bin | 4,096 | 514 | 4,096 | 514 |

This explains the suspicious transfer volumes in Table 3 on page 9. For seed 123, the CSV records hot probability 0.4554, miss probability 0.0932, two 128-byte heads and a 4,096-byte cold extent. Under the benchmark's own address model, the expected returned bytes per BlockPack query are:

```text
0.4554 * 256 + (1 - 0.4554 - 0.0932) * 4096 = 1965.5168 bytes
```

The CSV reports 188.9188 bytes per query. Seeds 456 and 789 have the same order-of-magnitude discrepancy. This is not a small sampling difference. The timed operations did not reliably fetch the intended payloads, so the replication's byte totals and relative latencies cannot validate the claimed serving path.

Required revision: use binary descriptors, detect unexpected short reads for valid records, and rerun every replication variant. Regenerate Table 3 and its figures. File API call counts may still describe the program's control flow, but they are not physical SSD I/O counts. This finding does not by itself invalidate the older 1,000-query run, which has different provenance.

### TR1. The promotion panel is labeled as a comparison with the wrong baseline

Severity: major. Confidence: high.

Figure 2 on page 7 of the technical report labels the lower-right panel as benefit-per-byte versus an oracle. Its caption and nearby prose repeat that interpretation. The bars use `ratio_wins`, `ratio_ties` and `ratio_losses` from the summary. [The analysis computes those counts against highest-stall](<C:/Users/Kaboom/Desktop/SSD mamba/_local_paper_studies/2026-10-21/round2/experiments/analyze_results.py:39>), and [the figure generator labels them as oracle comparisons](<C:/Users/Kaboom/Desktop/SSD mamba/papers/build_paper_figures.py:453>).

The LUT2 bars therefore mean two wins, fourteen ties and eight losses against highest-stall. They do not show two wins against the enumerated optimum. Appendix E describes the comparison correctly.

Required revision: relabel the panel and all referring prose as a highest-stall comparison. If an oracle comparison is desired, calculate regret or optimal-selection frequency from the oracle records and plot it separately.

### TR2. The packed-execution panel adds a decode charge to the wrong path

Severity: major. Confidence: high.

The lower-left panel of the same figure claims to show packed total cost divided by resident GEMV cost. [Its numerator is decode median plus packed-GEMV median](<C:/Users/Kaboom/Desktop/SSD mamba/papers/build_paper_figures.py:444>). The measured packed path directly invokes `lut2_gemv`; the separate full decode belongs to the decode-once-and-retain path.

For `blocks.0.att.key.weight` with U8, the components are 1.9114 ms for full decode, 0.1811 ms for packed GEMV and 0.1101 ms for resident GEMV. The chart displays about 19.00. The packed/resident component ratio is about 1.64. For the LUT2 version it displays 46.27 instead of the packed/resident component ratio of 14.53.

Required revision: choose and name the intended comparison. Use packed GEMV divided by resident GEMV for those component costs. Use full decode plus resident GEMV for a constructed one-use retained cost, or preferably use the directly timed one-use sequence records. Do not label decode plus packed GEMV as either path. The raw crossover experiments in Appendix B are separate measurements and are not invalidated by this plotting error.

### C1. The stated 50% thermal point is arithmetically wrong

Severity: correction required. Confidence: high.

Paper 2, page 5, says that the declared parameters give 98.8 degrees C at 50% active duty. [The source statement is here](<C:/Users/Kaboom/Desktop/SSD mamba/papers/paper2_compression_thermal.tex:190>). The equation gives:

```text
35 + 12 * (10 * 0.5 + 1.5 * 0.5) = 104.0 degrees C
```

The 10% value, 63.2 degrees C, is correct. The figure generator uses the stated equation, so the 50% prose also disagrees with the plotted curve. Correct the value and derive the textual checkpoints from the same calculation as the figure.

## Review of the focused precision paper

### What is supported

The study performs a meaningful matched intervention. The large matrices and input tokens remain fixed while normalization treatment changes within the group-128 control policy. The evidence-only analysis reproduced these contrasts:

| Pilot | Dense-normalization minus all-U8 loss, nats per target | Conditional 95% interval | Windows favoring dense normalization |
| --- | ---: | --- | ---: |
| Endpoint | -0.1649249 | [-0.1995876, -0.1305025] | 8 of 8 |
| Midpoint | -0.1963917 | [-0.2855549, -0.1049658] | 7 of 8 |

The remaining midpoint loss change relative to the native reference is +0.0034160 nats per target. The manuscript correctly calls this penalty reduction and does not claim quality equivalence. The code's teacher-forced target progression agrees with the stated 32-context-token and 128-target protocol. I found no calculation error in the main contrast.

The disclosure of exploratory endpoint treatments, shared text files, conditional resampling and overlapping data between the two manuscripts is appropriate. The bootstrap uses windows rather than pretending that 1,024 targets are independent replications. The exact sign values are also correct under the stated sign calculation.

### P1. The evidence does not identify a general recurrent-model phenomenon

Importance: major for a full research paper.

There is one checkpoint, one evaluator, two source files and short state resets. The midpoint windows are complementary selections from those files. Their agreement strengthens a local observation but does not establish independent replication across checkpoints or corpora. The limitations section already acknowledges this, so this is a publication-sufficiency concern, not an accusation of undisclosed generalization.

A useful minimum follow-up would freeze the policy, evaluate another checkpoint and an independently selected corpus, and include substantially longer continuations. Add per-corpus results to the main table. The existing paired normalization effects are -0.1764 and -0.1535 nats for WikiText and PTB at endpoints, and -0.0863 and -0.3065 at midpoints. Their direction agrees, while their magnitudes differ enough to deserve visibility.

### P2. The normalization family is too coarse to explain the result

Importance: major for scientific contribution.

The LUT2 family screen identifies a sensitive collection of tensors under a severe treatment. It does not explain the U8 effect. Block normalization weights, biases and attention normalization parameters can have different roles. A large aggregate effect could be concentrated in one tensor or one block.

Add tensor- or layer-level preservation ablations, reconstruction error after the native conversion, and longer state-drift traces. Distinguish quantizer behavior from bridge conversion effects. Retaining the entire normalization family is a sensible diagnostic policy, but the current evidence supplies little mechanism beyond that policy.

### P3. Contribution and byte trade-offs need a clearer experimental target

Importance: major for a methods submission.

The paper correctly cites RWKVQuant and does not claim to invent sensitivity-aware quantization. That restraint leaves a modest contribution: a reproducible implementation-specific contrast. A full methods paper needs a reproduced relevant baseline, or a more substantial finding about when normalization preservation is necessary.

Report complete logical bytes for every control policy, including extrema, headers and preserved native tensors. The changed-target records already contain useful accounting: all-control U8 group 128 encodes 5,435,136 elements in 5,776,936 bytes, while group 32 uses 6,796,024 bytes. Element fractions alone do not define an efficiency trade-off. A matched-total-byte alternative would show whether preserving normalization is a good allocation decision rather than simply a more expensive policy.

Packed-runtime speed is unnecessary for a narrowly framed numerical note. It becomes necessary if the work is presented as an efficient deployment method.

### P4. The new contrast figure dilutes the main result

Importance: minor to moderate.

Figure 2 includes a large LUT-repair contrast whose method is not developed in this focused paper. The common horizontal scale makes the normalization and group-size effects difficult to inspect. Move the LUT contrast to the technical report or use separate axes with methods explained in each document. The normalization contrast should remain visually central.

Recommendation: major revision for a focused experimental note; weak reject for a full methods paper at its current scope. Confidence is high in the recorded local effect and moderate in any broader interpretation.

## Review of the technical report

Correct TR1 and TR2 before release. Beyond those errors, the report is more careful about its claims than the historical drafts. The equal-byte LUT comparison is useful even though its repaired model still has a large loss penalty. The negative promotion results are worth retaining. Exact continuation checks support the stated serialization behavior on tested trajectories.

### T1. The system's advertised memory and storage setting is not evaluated jointly

Importance: major for a systems research submission.

The quality studies use dense uploads; the kernel studies use three isolated matrices; the session study uses warm local payloads; and promotion is replayed. None measures complete quality-qualified inference under a constrained total process-memory budget with physical SSD traffic. The report explicitly says so. Its conclusion is therefore reasonable as documentation, but the experiments do not establish the advantage of the engine as a complete system.

For a systems submission, select one practical workload and compare resident, constrained-memory and streaming configurations at equal quality and memory accounting. Record process memory, native allocations, page-cache policy, bytes transferred at the device, prefill time and decode time. Compare against a relevant implemented offload baseline. Keep the existing isolated studies as explanations of the complete result.

### T2. Timing results need uncertainty and workload breadth in the report itself

Importance: moderate.

Appendix C reports ratios of medians from five paired trials. The recorded paired ranges are 0.913 to 1.235 at one session, 1.557 to 2.103 at two sessions, and 3.033 to 3.821 at four. The wide one-session range is a useful warning about this timing protocol. Show the paired points or ranges, and avoid interpreting all variation as a scheduling effect.

Sequential singleton requests versus a simultaneous batch establishes a batch-completion benefit for the tested workload. It does not isolate all causes of that benefit or establish fairness under arrivals. Add unequal lengths and arrivals if a serving claim is intended. The current text's equality claim is correctly limited to decoded text.

For Appendix D, clarify that the 30 continuation checks contain repeated identities and related trajectories. Three fresh-prefix checks provide the independent uninterrupted comparison. The manuscript already describes this distinction; retain it wherever the total count is summarized.

Recommendation: major revision, then publishable as an evidence-bounded technical report. A competitive systems paper needs the joint evaluation above.

## Review of BlockPack

BP1 blocks interpretation of the new Windows replication. Two further problems concern the proposed mechanism itself.

### BP2. The capacity inequality does not establish that a semantics-preserving layout exists

Importance: blocking for the architectural claim.

The paper assumes a function that maps every query's candidate set into one extent when `K * s <= B`. That inequality checks whether one isolated set fits. It does not construct a layout for overlapping sets of shared hash-table rows.

For example, two keys may require rows {a, b} and {a, c}. Serving both from one extent can force duplication of a or co-location of a, b and c. A large connected set of such constraints can exceed one extent even though each query individually needs only two records. The paper must specify how it handles these global constraints, how much data it duplicates and how updates reach every copy. Storing pointers does not make the value fetch fit in the same transaction.

There is also a semantic mismatch. Engram's Section 2.2 retrieves multiple head embeddings and concatenates them. BlockPack's retrieval steps describe testing candidates and recovering a winning entry. Explain whether all original embeddings are returned and give equality evidence. Deterministic key formation alone does not establish compatibility.

### BP3. The benchmark avoids the difficult address and equality problem

Importance: major.

For ordinary cold keys, [_cold_index returns the same cold_id for each head](<C:/Users/Kaboom/Desktop/SSD mamba/papers/blockpack_benchmark.py:193>). It does not implement independent per-head hashes for those keys. [Preparation generates the head files and packed file from different random streams](<C:/Users/Kaboom/Desktop/SSD mamba/papers/blockpack_benchmark.py:371>), with no construction that packs the same logical values into the alternative layouts. Checksums are consumed but not used to assert identical returned embeddings.

The single-read behavior is therefore true by construction for this synthetic record layout. It does not demonstrate that the original shared multi-head tables can be repacked with the same semantics and bounded storage overhead. Misses also use out-of-range addresses that return EOF, which is not equivalent to hashing an unseen n-gram into an allocated table. The Bloom comparison needs an explicit membership contract.

Build one logical dataset, derive every layout from it, compare complete returned payloads and construct the original multi-head address mapping. Report storage amplification and include a contiguous bundling baseline. Randomize or alternate variant order, distinguish hot/cold/miss outcomes, and measure actual I/O on data larger than cache if SSD claims are retained.

The older protocol table also states a total row width of 128 bytes, while the historical byte totals are consistent with two 128-byte heads. Correct the dimensions or document the original configuration. Replace references to physical reads with file API reads unless device counters are provided.

Recommendation: reject in current form. Repair the data path and prove the layout construction before investing in more repetitions of the present benchmark.

## Review of paper 1, recurrent-state streaming

### F1. The Transformer comparison is not a structural lower bound

Importance: blocking for the central argument.

The abstract and introduction generalize from growing KV state to queue-depth-one random reads. The equation `L * n_h * T_random` assumes one independent storage service per context/head access. That is a deliberately poor locality assumption, not a consequence of attention itself. Dense attention can scan contiguous KV pages, and weight offload can stream Transformer weights too. Recurrent state removes context-dependent state growth, which is a real advantage, but does not uniquely enable sequential weight access.

Compare total weight and state bytes under explicit layouts and memory budgets. Include a contiguous or paged KV scan, enough queue depth to represent batching, and the recurrent-state transfer cost when that state is not resident. A general page model can use the number of pages and effective bandwidth instead of equating mathematical accesses with storage commands. Also specify whether the current KV equation is per layer or across the model; as written the layer factor is absent and the scope is ambiguous.

### F2. The claimed calibration is not demonstrated

Importance: major.

The companion paper script stores the printed bandwidth points. The older simulation imposes queue-depth utilization with `min(1, 0.85 + 0.0375 * QD)`, so much of the QD-1 versus QD-4 conclusion is built into the model. It supplies neither device trace residuals nor an out-of-sample validation of that curve. It also assigns a 16 GB/s Gen4 x4 ceiling and a 32 GB/s Gen5 x4 ceiling, about twice the one-direction encoded ceilings for those lane counts. Rated-bandwidth caps may hide that error for some scenarios, but it needs correction.

Use specification-informed scenario as the evidence label until a calibration dataset and fitting procedure are provided. Report fill/drain overhead and effective compute rates for the overlap model. The max-of-I/O-and-compute expression is an idealized steady-state limit, not exact finite-layer time.

Recommendation: reject as a full paper. A revised analytical note could compare explicit byte and page layouts without claiming architectural inevitability.

## Review of paper 2, compression and thermal behavior

Correct C1. The larger problems are the representation and the causal thermal claim.

### C2. Compression does not automatically lower duty cycle in a saturated workload

Importance: major.

The thermal calculation sets duty cycle to 10%. It does not derive that value from compressed bytes, request rate or compute time. At a fixed offered token rate, fewer bytes can reduce active time. If the runtime instead uses the saved time to generate more tokens and keeps storage saturated, duty cycle can remain near one.

Introduce an offered-load variable. Under a simple serial service model, `D = min(1, token_rate * bytes_per_token / effective_bandwidth)`. Compare fixed-demand and saturated-throughput regimes, then add calibrated power states or keep the temperature calculation explicitly conditional. The present abstract links compression to cooling more strongly than the model establishes.

### C3. The claimed compression pipeline needs an actual record specification

Importance: major.

The 2:4 example is valid under its selected four-bit position format. The claimed 32.02 MB LUT payload then requires a specified codebook scope, group structure, sparse-position encoding, padding and headers. Two index bits are not generally two total bits per weight. The current technical report demonstrates this itself with a three-bit total grouped representation in Appendix A.

The 1.25-fold entropy gain and read/decode times are scenario inputs. They do not show that a trained tensor distribution achieves those values, or that sparsity and LUT reconstruction execute through the proposed sparse compute path. The decoder also expands the payload, so input throughput, output-memory bandwidth and intermediate buffers need separate accounting. Specify the kernels and throughput basis rather than deriving nearly identical latency and byte ratios by assumption.

No quality result establishes that this particular sparse, low-bit pipeline remains useful. Retain the numerical note only as an illustration until an encoded artifact, byte breakdown, reconstruction checks and measured kernel path exist.

Recommendation: reject as a full paper. The current material is a conditional sizing example with a correct 10% thermal point and an incorrect 50% point.

## Review of paper 3, scheduling and prefetch

### S1. The largest speedups are assumptions divided by an assumed sweep time

Importance: blocking for the performance contribution.

The companion script assigns accepted counts 2.29, 2.07, 4.51 and 5.08, then divides each by a 1.25-second sweep. It does not derive acceptance from a model or charge scenario-specific draft, verification, rollback and state costs. The resulting throughput table is arithmetic conditional on its input gains.

Specify the proposal distribution, acceptance rule, quality contract, candidate tree, state management and verifier work. Define whether `k` includes a bonus target token. For an unpruned ternary tree of depth six, there are 1,092 non-root nodes, so tree size and pruning cannot be hidden inside the same baseline sweep time without justification. A schedule simulator needs an event trace and a conserved byte/compute budget, not just an accepted-token numerator.

### S2. The gate predictor is not evaluated against the obvious deterministic schedule

Importance: blocking for the proposed mechanism.

The dense streamed layer/chunk order is already known. A gate-based predictor needs a reason to outperform deterministic read-ahead or deadline-based prefetch. If gates instead choose a sparse subset of weights, define that subset, its quality effect and when the signal becomes available. Computing the next layer's gate may itself depend on the preceding layer's unfinished output.

The archived gate simulation assigns the 88% accuracy and overlap fractions. Its synthetic learning curve has a chosen plateau rather than a learned predictor evaluated on recorded gate activations. A prefetch hit rate used as an input cannot validate the mechanism that is meant to produce it.

Use a real trace, held-out predictions, deterministic lookahead and oracle baselines. Charge wrong reads, late reads, queue capacity and predictor overhead. Explain why the submission-overhead percentages and total-latency changes have different accounting denominators.

Recommendation: reject as a full paper. The shared-resource scheduling principle is reasonable, but the proposed gain mechanisms need implementations or trace-grounded derivations.

## Review of paper 4, resilient model arrays

### R1. The recovery script prints the claimed result instead of deriving it

Importance: blocking for the numerical recovery claim.

[The companion script stores 927, 1218, 5300 and 6984 ms directly](<C:/Users/Kaboom/Desktop/SSD mamba/papers/paper4_resilient_model_arrays_model.py:15>). It computes coding overhead but does not calculate recovery time from shard reads, erasure decoding and failure detection. Calling these values recomputed recovery results is too strong.

The older simulation contains a rough four-data/two-parity model and fixed decode-bandwidth assumptions, but those assumptions need to be in the paper's explicit model. Specify data and parity failures, bytes read from each survivor, PCIe and memory limits, decoder throughput basis, reconstruction destination and failure-detection delay. Reconstructing a shard into RAM is different from restoring durable redundancy on a replacement drive. State which event the reported recovery time measures.

### R2. The update comparison assumes the outcome it is intended to establish

Importance: major.

The script starts with 4,000 MB and 0.56 seconds for rewriting and 720 MB and 0.20 seconds for logging. Its write-amplification ratios are arithmetically correct. The 82% reduction and 2.8-fold time ratio follow directly from those choices. There is no workload or flash model that independently establishes them.

Define the update granularity, zone and erase-block sizes, compaction trigger, amortized compaction bytes and durability boundary. Separate writes issued by the application from physical NAND writes. Explain how accumulated low-rank adapter updates are represented and compacted without silently changing the model version seen by inference.

The two mechanisms are sensible established storage techniques, but their juxtaposition alone is not a demonstrated systems contribution. Evaluate their interaction under serving load, or narrow the document to an explicit design proposal.

Recommendation: reject as a full paper. A reconstruction of the model from independent inputs is needed before further sensitivity plots add evidence.

## Artifact and presentation issues across the set

### A1. Figure regeneration depends on an ignored private path

[The figure builder fixes its input root to _local_paper_studies](<C:/Users/Kaboom/Desktop/SSD mamba/papers/build_paper_figures.py:21>). The reproduction guide tells readers to run it from the repository, but the released evidence lives under an extracted `recorded/` tree. There is no argument selecting that tree. The evidence ZIP contains the resulting figures but not a portable route to regenerate both new report figures through this command.

Add an evidence-root argument or a builder inside the artifact that reads only released inputs. Keep manuscript compilation, evidence-only analysis, figure regeneration and native reruns as separate reproducibility claims. The existing hashes and portable offline text analysis are useful and should be retained.

### A2. The old release audit does not describe the current PDFs

The local `review/release_audit.json` reports ten report pages and six precision pages, with a pending manuscript license. The current PDFs have twelve and nine pages, and the current release metadata says the license decision is complete. Preserve that audit as a dated historical record or regenerate it for the exact package hashes. It must not be used as current validation.

The current packaged PDFs do match the current working PDFs. Both arXiv source ZIPs contain the matching current TeX. All three checked ZIPs passed CRC checks, and the release SHA-256 manifest matched its listed files. The stale audit is a provenance problem, not evidence that the current packages are corrupt.

### A3. Historical calculations need references and model validation

Adding sensitivity plots and scripts that reprint scenario inputs makes assumptions easier to inspect. It does not validate them. Each historical manuscript should distinguish an assumed parameter, a fitted parameter, a model prediction and a measured observation at every main table and abstract claim.

The historical streaming paper also attributes FlexGen to Zhen Zheng et al.; the primary record lists Ying Sheng first. Check the older bibliographies against the cited records. The current technical report has the first-author attribution correct.

Primary literature checked for positioning included RWKVQuant, arXiv:2505.03803; LLM in a flash, arXiv:2312.11514; FlexGen, arXiv:2303.06865; Engram, arXiv:2601.07372; Engram-Nine, arXiv:2601.16531; and Spectral-Sphere-Constrained Hyper-Connections, arXiv:2603.20896. This was a targeted check, not an exhaustive priority search. Retrieved metadata and method notes are preserved in the review directory.

## Revision priorities

1. Correct both report figure panels and the thermal arithmetic. Repair the BlockPack binary read path and mark the affected replication as invalid until rerun.
2. Make figure regeneration work from the released evidence. Update validation records to identify the current files by hash.
3. Concentrate research effort on the normalization result. Add a frozen independent checkpoint/corpus evaluation and targeted normalization ablations. Choose explicitly between a short numerical note and a full comparative methods paper.
4. Treat the technical report as documentation until a complete inference experiment demonstrates a quality-qualified memory/storage trade-off.
5. Resolve BlockPack's global layout and semantic-equivalence problem before more latency benchmarking. Reframe historical papers 1 through 4 as analytical proposals until their central inputs are independently justified.

The local normalization effect survives this audit. Several presentation and benchmark claims do not. Correcting the latter and expanding the former offers a clearer publication path than treating every scenario model as a separate completed research paper.

## 30 October revision follow-up

The revised paper set adopts the requested evidence hierarchy. The main report
now carries the measured findings, negative results and five supporting
technical evaluations. Appendix F connects Papers 1 through 4 and BlockPack as
technical notes, and the focused precision paper remains the only possible
companion. It shares data with the report and is not an independent replication.

The report's promotion panel now identifies highest-stall as its comparator,
and the packed-execution panel compares a packed GEMV against the decode-once
plus resident-GEMV path. The 50% thermal scenario is corrected to 104.0 degrees
C. Figure generation accepts the released evidence root and also regenerates
the follow-up precision figure.

The new 30 October protocol adds three validation text sources, a 2.9B
selected-window check, and unequal-prompt shared-session timing. These results
strengthen the local normalization-preservation observation and show shorter
completion for the tested two- and four-session batches. They still do not
establish downstream quality equivalence, physical-SSD traffic, or the
complete memory and quality advantage of an integrated compressed runtime.
BlockPack remains a proposal: the Windows replication is still withdrawn, and
the global layout and output-equivalence problems remain unresolved.

The editable manuscripts and PDFs were rebuilt. The 22 October release ZIPs
and metadata remain an older snapshot; they do not contain this follow-up.
Before submission, prepare a new package and repeat the package-level hash,
source-compilation and rendering checks. The 30 October follow-up does not
remove the review's concerns about one-host timing, selected windows, limited
checkpoint breadth, or unmeasured device traffic.

## Reviewed manuscript files

- [Focused precision paper](<C:/Users/Kaboom/Desktop/SSD mamba/papers/research_2026/01_recurrent_control_precision.pdf>), 9 pages.
- [Main technical report](<C:/Users/Kaboom/Desktop/SSD mamba/papers/research_2026/main_technical_report.pdf>), 12 pages.
- [BlockPack](<C:/Users/Kaboom/Desktop/SSD mamba/papers/blockpack_engram_paper.pdf>), 12 pages.
- [Paper 1](<C:/Users/Kaboom/Desktop/SSD mamba/papers/paper1_o1_streaming_foundation.pdf>), 7 pages.
- [Paper 2](<C:/Users/Kaboom/Desktop/SSD mamba/papers/paper2_compression_thermal.pdf>), 6 pages.
- [Paper 3](<C:/Users/Kaboom/Desktop/SSD mamba/papers/paper3_scheduler_prefetch.pdf>), 6 pages.
- [Paper 4](<C:/Users/Kaboom/Desktop/SSD mamba/papers/paper4_resilient_model_arrays.pdf>), 7 pages.
