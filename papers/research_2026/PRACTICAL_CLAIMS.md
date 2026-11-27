# Practical claims and supporting evidence

Revision: 25 November 2026. This ledger states what the measured engine can
support in the manuscripts. The practical value is in choosing precision,
CPU execution and request grouping with explicit resource costs. Product
quality and acceptable response time remain application decisions.

## Claims carried into the drafts

| Claim | Quantified support | Practical use and scope |
| --- | --- | --- |
| Selective precision is an efficient use of encoded control bytes. | Preserving normalization removes 99.48% and 99.57% of the measured U8 loss penalties for 2.88% and 1.43% more encoded control bytes on 0.1B and 2.9B. | A concrete pack-policy choice. Counts are encoded controls, with all large matrices unchanged in this intervention. |
| Normalization preservation transfers to a complete grouped-U8 pack for a fixed runtime quality gate. | The full g32 pack retaining 196 BF16 normalization tensors passes the existing three-prompt, eight-step gate (top-10 overlap 0.90, max KL 0.0114, max state relative L2 0.0333); the otherwise matched all-U8 pack fails all three. Preserving norms adds 802,816 payload bytes (0.022%). | This integrates the policy with native grouped-U8 execution. It does not lower mean loss on the six reused windows: the mixed-minus-uniform difference is +0.000591 nat with a conditional interval [-0.011750, 0.012932]. The probe is a scoped qualification, not task-quality evidence. |
| Equal byte counts can hide large precision-allocation differences. | At 5,860,112 encoded control bytes, bias preservation has 0.124876 lower mean NLL than scale preservation on six fresh 0.1B windows. | Prioritize numerical role when designing a representation. It is an exploratory component result, with no optimality claim. |
| The executed g32 pack tracks the native reference closely on the tested text. | Mean NLL increases by 0.003755 versus 0.159123 for the local native Q4_K artifact; top-one agreement with FP16 is 97.92% versus 82.81%, over 384 positions. | A measured quality and resource option for this 2.9B checkpoint. Agreement is not task accuracy; no equivalence margin or calibrated-method superiority is established. |
| Active payload, installation files and working set lead to different deployment decisions. | The g32 payload is 3,689,844,744 bytes versus 5,898,633,804 for FP16. For the tested 2.9B pack, a 35,504-byte native plan now replaces the FP16 file at deployment and passes exact token, logit and state parity, including while the source file is absent. Under mmap, median peak process working set is 6.382 GB versus 6.625 GB for resident FP16. | Count all required files and complete process memory when planning deployment. Counting only the packed payload and planning input, the tested plan reduces model-artifact storage by 61.5%; other required model and runtime files are excluded, and this is not a RAM reduction. |
| The read interface exposes a working-set and latency tradeoff. | The pread cohort lowers median peak process working set from 6.382 to 2.875 GB, a 54.95% reduction, while repeated requests take 5.91 times as long. | Three fresh request processes, measured after the mmap cohort. The quality diagnostic covers 64 matching targets, and system-wide cache is outside process working set. |
| Shared layer sweeps reduce repeated work for fixed simultaneous batches. | Four requests deliver 64 tokens in median 11.232 seconds versus 39.536 sequentially, a 3.52-fold completion ratio and 75% fewer logical provider bytes. | Faster completion for this warm 0.1B fixed batch. It does not establish an online arrival policy or a physical SSD saving. |
| Shared-layer throughput rises with fixed-batch size on one additional workload. | On a separate four-token sweep, median independent/shared speed ratios were 1.16x, 1.76x, 2.25x and 2.64x at 1/2/4/8 sessions; exact output parity held in all 16 paired trials. A separate counter audit found 20%–72.5% fewer logical provider bytes as batch size increased. | Standard RWKV-7 G1D 0.1B, BF16 pack, ChatRWKV CPU, warm host cache. Four timing pairs per size; no physical SSD, online-arrival or fairness claim. [Protocol and raw results](evidence/2026-11-25-shared-scaling/RESULTS.md). |
| The shared-provider-byte reduction repeats on a second checkpoint. | The two-layer 0.01B benchmark shows 20%, 50%, 65% and 72.5% lower logical provider bytes at 1/2/4/8 sessions, with exact greedy outputs in all 16 paired runs. Median timing ratios are 1.97x, 1.56x, 2.33x and 2.05x; the two-session interval spans 0.63x–3.43x. | Small same-host, same-backend replication only; low-load timing is noisy and the model does not establish transfer to commercial sizes. [Evidence](evidence/2026-11-25-shared-scaling-001b/RESULTS.md). |
| Shared execution also runs on the tested RWKV-7a deep-embedding pack. | At four sessions it completed in median 30.58 s versus 80.45 s sequentially, with matching decoded text and 65% fewer logical provider bytes. | Exploratory, two pairs per size, same CPU host and ChatRWKV backend. [Evidence](evidence/2026-11-25-shared-scaling-rwkv7a/README.md). |
| Shared execution keeps the tested sessions internally separate. | Token IDs and every inspected state byte match singleton references in seven comparisons at 112 positions. Maximum absolute logit difference is 0.000038147. | Supports correctness of the tested fixed-batch path. The public backend exposes only the first batch session's continuation state. |
| The local HTTP worker pool trades process memory for concurrent capacity. | On the 0.1B BF16 pack, four workers delivered 2.20 aggregate tok/s for four simultaneous requests versus 1.27 with one worker (1.73x); at eight requests the rates were 2.03 versus 1.36 tok/s (1.49x). Output parity was exact and failures/rejections were zero. | One Windows CPU host, fixed four-token waves, warm cache. Four workers used 4.03 GB total worker RSS versus 1.03 GB for one. Throughput did not scale linearly; single-request performance did not improve. [Protocol and full evidence](evidence/2026-11-25-http-workers/RESULTS.md). |
| Worker-backed API token usage now reports generated tokens correctly. | The pre-fix pilot returned zero completion tokens for successful requests; after fixing the token-id API metrics boundary, the full service study recorded 184/188/196 generated tokens including warmup for 1/2/4 workers and exact per-request counts. | An implementation correction verified on the measured HTTP workflow. It is API accounting correctness, not a model-quality result. |
| Shared execution offers a middle service policy for the measured staggered trace. | Median last response was 74.82 seconds for one worker, 45.40 for one shared engine and 35.78 for four workers. Measured peak Job commit medians were 1.202, 1.019 and 4.125 GiB. The shared policy cut logical provider bytes by 40%; all 108 responses matched by text and usage. | Same endpoint and pack, three fresh repetitions per policy, two threads per engine. Four workers can use more CPU in aggregate. [Raw trace and audit](evidence/2026-11-25-http-shared-trace-v2/README.md). |
| Grouping queued requests helps within the same service topology. | In three paired zero-wait trials, a group limit of four reduced median last response from 61.12 to 47.51 seconds and logical provider work from 16.33 to 11.43 GB. Both arms used 1.019 GiB median peak Job commit; all 72 responses matched. | Same single-process queue and two configured library threads. Groups never exceeded two on this trace, so the comparison does not tune the maximum group size or establish an SLO. [Audit and protocol](evidence/2026-11-25-http-queue-control/README.md). |
| Reopening a warmed pack is not a valid cold storage control on this host. | Across three 128 MiB replays, reopening produced 0/0/102,400 bytes on the device counter. The unbuffered control produced 134,217,728/134,217,728/134,234,112 bytes. All replays returned identical data. | Measures real device counters for weight-span retrieval. It does not measure device behavior during inference or assign background reads to the engine. [Probe evidence](evidence/2026-11-25-disk-cache-probe/README.md). |
| Identical inference can produce very different SSD traffic depending on file caching. | All six 2.9B native runs matched five tokens and 19.62 GB logical provider bytes; device reads were 2.53–20.02 MB buffered and 19.624–19.660 GB unbuffered. | Same aligned read implementation with the Windows cache flag toggled. Counters cover the device; times do not isolate latency or prove a throughput limit. [Generation control](evidence/2026-11-25-generation-io-v2/README.md). |
| ChatRWKV CPU worker admission now accounts for measured runtime overhead. | The prior manifest estimate was 0.552 GB per worker versus observed median RSS 1.010 GB. A backend-specific allowance now estimates 1.089 GB for the measured pack, 1.08x observed median. | Calibrated from one local host/backend/model. The estimate is not a hard memory cap or a guarantee for other backends. [Recalibration record](evidence/2026-11-25-http-workers/ENGINE_FOLLOWUP.md). |
| A pack-bound metadata plan can replace the full native planning checkpoint at deployment for one 2.9B pack. | The 35,504-byte plan replaces a 5,898,633,804-byte FP16 file; generation produced exact token, logit and state hashes, and succeeded while the source file was absent. Model-artifact storage (pack weight payload plus plan) is 61.5% below the corresponding pair using the FP16 checkpoint. | One 2.9B G1G pack, one CPU host and one four-token prompt. Plan creation needs the FP16 file once. Startup improvement and general RWKV-7 compatibility are not established. [Protocol and records](evidence/2026-11-25-native-plan/README.md). |
| The vocabulary-head representation and native weight format affect deployment under an enforced commit limit. | At 5 GiB, streamed U8 with a packed vocabulary head completed at 4.061 GiB peak Job commit, versus 4.382 GiB with a dense head and exact token parity. Resident Q4_K also completed (4.148 GiB); resident FP16 failed. All four completed at 9 GiB. | One trace per cell with three staggered 12-token requests. Packed-head process working set still reached 5.20 GiB; this measures private commit, not physical RAM or a service objective. [Protocol and raw failures](evidence/2026-11-25-native-commit-budget/README.md). |
| Allocation diagnostics guide changes even when a lower cap still cannot be met. | The candidate avoids a duplicate full-size U8 cast. At 5 GiB the packed-head replay used 3.740 versus 4.061 GiB peak Job commit with all 36 tokens unchanged, and dense-head commit was unchanged to three decimals. The resident FP16 loader now gives an explicit buffer allocation error under the 3.5 GiB cap. | One before-and-after trace per condition and two source changes. Neither streaming path completed at 3.5 GiB; no broad lower-memory or speed guarantee. [Replay evidence](evidence/2026-11-25-native-commit-replay/README.md). |
| Reading selected embedding rows lowers private commit while preserving inference output. | Both 2.9B row-lookup runs completed at 3.5 GiB where both dense runs stopped during the embedding cast. With both arms successful at 5 GiB, median peak private commit was 2.738 versus 3.740 GiB, with identical tokens and final logit/state bytes. | Matching mmap pack, DLL, packed head, and FIFO requests. Working set still reached about 4.29 GiB on row lookup at 3.5 GiB. [Row-lookup evidence](evidence/2026-11-25-native-row-embedding/README.md). |
| The row path accepts longer prompts under the tested private commit cap, but prefill remains slow. | Both row processes completed at 3 GiB for 32 and 256 controlled IDs. All 24 measured requests matched by prompt. The 256-token prefill took 98.9–166.9 s, of which embedding lookup was at most 0.054%. | One host, synthetic IDs, two generated tokens, no dense arm at 3 GiB. Peak working set reached 4.29 GiB. [Context study](evidence/2026-11-25-native-embedding-context/README.md). |
| Saved-state continuation is a usable mechanism in the tested native path. | Thirty recorded comparisons match generated tokens, final logits and final-state bytes, including disk-only restores and fresh uninterrupted-prefix references. | A building block for pausing individual sessions. Crash recovery, concurrent writers and external continuation of every batched session need separate work. |
| Repeated instructions can reuse native recurrent state without changing the observed outputs or paying for a second provider sweep on a miss. | The [two-model replay](evidence/2026-11-25-native-prefix-single-sweep/README.md) matched tokens, final logits and state. Capturing the state during the ordinary sweep added zero logical provider bytes in four cold comparisons. In a [separate timing study](evidence/2026-11-25-native-prefix-timing/README.md) with a primed memory entry, median first-token time fell from 50.99 to 5.14 s at 2.9B. | Warm requests still load weights for their suffix. A 2.9B entry holds 20.625 MiB before transient copies. This in-memory replay does not establish device traffic, HTTP or persistence behavior. |

## Which vectors should get the same BF16 budget?

A [loss-calibrated selection](evidence/2026-11-24-calibrated-allocation/SELECTIONS.md) keeps all 24 and 64 attention-normalization vectors, respectively, while moving 25/76 and 73/196 total slots to recurrent vectors. The selected record identities and aligned file sizes were checked directly against the matched normalization policies; the exported codec maps are available in the evidence directory. This gives developers two concrete allocations for each checkpoint, with reproducible bounds on exactly which bytes changed. A comparison of calibration scores alone is insufficient to choose a deployment policy.

On 0.1B, the two equal-byte contenders differ in fidelity to the distribution even though their top-one counts match. In the [native scorecard](evidence/2026-11-24-calibrated-allocation/small_native_report.md), calibrated minus normalization NLL is −0.001869 nats/target (conditional 95% interval −0.005643 to +0.000594), while KL decreases by 0.000200 nats (interval −0.000289 to −0.000118 for the signed change). Each agrees with the FP16 top prediction on 556/576 observed targets. On the [grammar task](evidence/2026-11-24-calibrated-allocation/small_task_review.md) the two policies make identical decisions, with 248/256 correct. A secondary fidelity improvement is useful for an application that needs to reproduce the source distribution; these observations do not establish higher accuracy.

On the complete 0.1B model, both allocations occupy 240,226,312 aligned weight-file bytes, exactly the length of the all-U8 weight file too. The extra 43,168 tensor-record bytes fit within existing alignment gaps. On 2.9B the same preservation policy adds 374,752 record bytes and 802,816 aligned file bytes over all-U8. These numbers exclude JSON metadata. At context 256 the normalization allocation changes mean NLL by −0.018811 nats/target relative to one prespecified width-matched allocation (conditional 95% interval −0.037922 to −0.002962). Top-1 agreement with FP16 is 96.53% versus 88.37%. Three windows per source, four sources, 48 targets per window: 576 unique target positions. See the [checkpoint report](evidence/2026-11-24-matched-budget/small_results.md) for both contexts, all baselines, and all paired windows. This does not establish the best allocation over all vectors or task-level performance.

## Actual CPU comparison

The primary quality comparison has six windows from three files, with 64
context and 64 target tokens in each window. All configurations see identical
tokens. The g32 comparison changes representation and execution together.

| Configuration | Active weight GB | NLL change vs FP16 | Repeated 16-token request, s | Peak process working set, GB |
| --- | ---: | ---: | ---: | ---: |
| Native FP16 resident | 5.899 | 0 | 6.447 | 6.625 |
| Grouped U8 g32, mmap | 3.690 | +0.003755 | 12.863 | 6.382 |
| Native Q4_K resident | 2.281 | +0.159123 | 4.771 | 3.008 |
| Grouped U8 g32, pread, exploratory | 3.690 | Only 64 targets checked | 75.976 | 2.875 |

Request and working-set values are medians of three fresh processes per row.
Each process measures load, first request and repeated request. The g32
first-request median is 17.136 seconds, compared with its 12.863-second
repeat. Lower reported load time alone therefore does not establish shorter
time to the first complete answer. Native Q4_K supplies the shortest requests
and lowest working set among the three primary configurations, with the larger
selected-window loss increase. The g32 option is useful where that measured
fidelity difference matters enough to accept its resource cost.

The ordinary conditional window-bootstrap interval for the g32 loss
difference is [-0.003165, 0.011839] nats per target. For Q4_K it is
[0.109725, 0.206146]. These are descriptive intervals for six selected
windows, not whole-corpus uncertainty or evidence of equivalence. Training
overlap is unknown. All measurements use one CPU host.

## Read-interface chronology

The pread extension was selected after the complete mmap quality result and
early timing replicates were known. Its first complete quality window took
303.62 seconds, compared with 50.87 seconds under mmap. All 64 target records
in that window match. The remaining planned quality windows were not
completed. The original protocol, partial native record and
[`deviation.json`](evidence/2026-11-12-practical-pread/deviation.json) are
retained.

A separate protocol was then frozen before running three pread request
trials. Its [analysis](evidence/2026-11-12-practical-pread-timing/analysis.json)
reports complete load, first-request, repeated-request and working-set
measurements. It keeps the numerical diagnostic at 64 targets and does not
impute the other 320 targets. Median load, first-request and repeated-request
times are 7.166, 89.489 and 75.976 seconds. Repeated-request times range from
74.461 to 80.730 seconds. The median peak process working set is
2,875,404,288 bytes, compared with 6,382,391,296 under mmap. That is a 54.95%
reduction, paired with a 5.91-fold repeated-request time. Median peak private
commit remains 4,820,869,120 bytes.

The cohorts are consecutive rather than interleaved I/O treatments. A
working-set reduction can leave system-cache pages and committed private
allocations outside the reported resident set. It is not a demonstrated
minimum device-RAM requirement. This result supports a choice about read
interface and buffer ownership when process residency matters more than
response time, with the memory and quality scope stated explicitly.

## Evidence map

| Result | Saved evidence | Runner or analysis |
| --- | --- | --- |
| Precision cost and penalty removal | [October summary](evidence/2026-10-30/summary.json), [small raw losses](evidence/2026-10-30/quality_small.json), [large raw losses](evidence/2026-10-30/quality_large.json) | `experiments/consolidation_study.py`; identity-checked reanalysis in `evidence/2026-11-12/followup_audit.json` |
| Equal-byte components and source precision | [Component analysis](evidence/2026-11-12/normalization_analysis.json), [complete component record](evidence/2026-11-12/normalization_components.json) | `experiments/normalization_study.py`, `experiments/reproduce_normalization.py` |
| Executed pack quality and complete requests | [Primary analysis](evidence/2026-11-12-practical/analysis.json), [protocol and file hashes](evidence/2026-11-12-practical/protocol.json), [record guide](evidence/2026-11-12-practical/README.md) | `experiments/practical_deployment.py` |
| Matched complete-pack normalization and runtime qualification | [Paired analysis](evidence/2026-11-24-packed-norm/analysis.json), [frozen protocol](evidence/2026-11-24-packed-norm/protocol.json), [scope and reproduction](evidence/2026-11-24-packed-norm/README.md) | `experiments/packed_norm.py`; full packs are local inputs identified by hash |
| Equal-budget complete packs | [Protocol and source identities](evidence/2026-11-24-matched-budget/protocol.json), [study guide](evidence/2026-11-24-matched-budget/README.md) | `experiments/matched_budget.py`; `experiments/review_matched_budget.py` independently checks the complete record |
| Weight-space reconstruction | [Per-tensor squared error](evidence/2026-11-24-budget-weight-error/README.md) | `experiments/budget_weight_error.py`; more squared error is removed by the control set on both checkpoints, before native conversion |
| Native planning-file structure | [File-level counts](evidence/2026-11-24-native-inventory/native_header_inventory.json) | `experiments/plan_inventory.py`; offline bytes only, no new loader or request |
| Read-interface diagnostic and requests | [Original deviation](evidence/2026-11-12-practical-pread/deviation.json), [timing analysis](evidence/2026-11-12-practical-pread-timing/analysis.json), [timing record guide](evidence/2026-11-12-practical-pread-timing/README.md) | Frozen original extension `experiments/practical_io.py`; completed request study `experiments/practical_pread_timing.py` |
| Shared-batch completion and provider work | [Complete paired trials](evidence/2026-10-30/systems.json) | `experiments/consolidation_study.py`; rates and byte reductions recomputed by `experiments/capture_practical_claims.py` |
| Every-session correctness | [Complete per-position record](evidence/2026-11-12-shared-parity/results.json), [frozen protocol](evidence/2026-11-12-shared-parity/protocol.json) | `experiments/shared_session_parity.py` |
| Exact saved-session continuation | [Unchanged historical record copied for this revision](evidence/2026-11-12-practical/supporting_recorded/state_continuation.json) | Original continuation runner in the historical research artifact; 30 exactness checks recomputed by the claim capture |

[`practical_claims.json`](evidence/2026-11-12-practical/practical_claims.json)
collects the derived values and source hashes. Recompute it to a fresh path:

```powershell
python papers/research_2026/experiments/capture_practical_claims.py --output tmp/practical-claims-check.json
```

See [REPRODUCE.md](REPRODUCE.md) for native and saved-evidence commands. The
new records bind the engine sources, native library, checkpoint and packs to
hashes. Per-target records and request traces are retained; model weights,
complete corpora and state snapshots remain local inputs.

`experiments/audit_practical_claims.py` reruns both frozen saved-evidence
analyses in fresh directories, compares every numerical result and
recaptures the derived claims. It also checks source identities and the
per-position shared-session summaries. The audit and final manuscript hashes
are saved alongside the primary evidence.

## Positioning limits that matter

The current g32 streaming command requires 9,588,478,548 bytes in its two
large model files, before metadata and shared runtime assets. The active
payload reduction therefore cannot support a smaller-installation claim.
Provider byte reductions also do not measure SSD device traffic. The timed
batch study saves text, while the separate diagnostic supplies token and
state checks for the current engine; its correctness evidence is not
retroactively attributed to every historical timing trial. These distinctions
keep the practical claims tied to what the engine actually measured.

## Completed calibrated comparison

| Checkpoint | Native NLL, calibrated minus normalization (conditional 95% interval) | Grammar correct, calibrated | Grammar correct, normalization |
| --- | ---: | ---: | ---: |
| 0.1B | -0.001869 [-0.005643, +0.000594] | 248/256 | 248/256 |
| 2.9B | +0.000828 [+0.000170, +0.001528] | 246/256 | 246/256 |

Both choices have the same number of BF16 slots, tensor record bytes and aligned weight-file bytes. Only observed-token NLL at context 256 is the native primary contrast. The grammar task uses a common decoded-weight evaluator with a separately reported native spot check. See the [audited results](evidence/2026-11-24-calibrated-allocation/RESULTS.md).
