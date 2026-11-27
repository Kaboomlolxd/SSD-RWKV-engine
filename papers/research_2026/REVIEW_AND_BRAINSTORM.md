# Independent manuscript review and research plan

> Historical review. Journal submission is no longer planned.

Review date: 24 November 2026. This review covers the combined manuscript as
of the pre-follow-up editorial review, its focused precision predecessor, the software paper draft, the
four older design notes and BlockPack. It supplements
[`PEER_REVIEW_2026-10-27.md`](../PEER_REVIEW_2026-10-27.md) and the
[evidence and journal plan](JOURNAL_PLAN.md). It is based on the current
sources, saved evidence, prior review findings and official venue guidance.
No fresh inference or storage-device experiment was run for this editorial
pass.
This review records the editorial assessment made before the complete-pack
follow-up; the experiment and revised priority are appended below.

## Overall assessment

The combined manuscript is a promising empirical systems case study and a
useful technical report. Its strongest result is the paired observation that
preserving RWKV-7 normalization controls sharply reduces the selected-window
teacher-forced loss penalty of grouped-U8 control quantization on two
checkpoints. The paper has strong experimental provenance: frozen protocols,
per-target records, identity checks, code hashes, detailed byte accounting and
reanalyses are available. The work also does a good job distinguishing active
payload, required model files, working set, process commit and logical
provider bytes.

The main gap at the time of the review was integration. The subsequent
complete-pack experiment closes that gap narrowly: a grouped-U8 g32 pack
retaining BF16 normalization passes the fixed multi-step quality gate, while
the matched all-U8 pack fails. It does not lower selected-window NLL, establish
a task-quality improvement, or improve request time over the existing
native-safe pack. The need for broader quality, memory-budget and hardware
evidence remains.

The empirical limits are material, not fatal to the local findings: one CPU
host, three familiar text sources with unknown training overlap, selected
windows, no held-out task evaluation, and 384 targets in the primary deployed
pack quality comparison. The reported bootstrap intervals are appropriately
conditional on these windows. Do not describe them as model-population or
corpus-wide evidence, and do not call an interval spanning zero evidence of
equivalence.

## Paper-by-paper disposition

| Manuscript | Assessment | Recommendation |
| --- | --- | --- |
| `research_2026/main_technical_report` | Strongest active manuscript. It now links a dense control intervention to an executable mixed-precision pack qualification, with explicit limits on NLL, timing and scope. | Keep as the single active research paper. Develop for SPE's systems story, or make a shorter TMLR version that centers the precision contrast and treats pack qualification as supporting evidence. |
| `research_2026/01_recurrent_control_precision` | Its data and principal question are already included in the combined manuscript; it shares evidence and is not an independent replication. | Retain as an archival working note. Do not submit it alongside the combined paper. |
| `software_2026/paper.md` | Clear statement of need and architecture, and the revised impact section now illustrates two research workflows. JOSS asks for a software paper that does not focus on new research results. It also cannot overcome the engine's license and public-history gates. | Keep as a draft. If the author elects to pursue JOSS/MLOSS later, document wider use and finish the draft AI disclosure with the tools and human review history. Do not change the license without an author decision. |
| Papers 1-4 | Useful design/analysis notes, not empirical systems papers. Their results depend on assigned scenario inputs; they do not validate storage performance, thermal behavior, speculative acceptance/prefetch gains, or recovery time. | Keep clearly labelled as proposals or conditional models. Promote one only after implementing its mechanism and replacing assumptions with trace-, device- or workload-derived measurements. |
| BlockPack | Remains a proposal. The earlier review found a Windows text-mode short-read defect in its replication benchmark and unresolved multi-head semantic equivalence/layout questions. | Do not submit or cite the withdrawn replication as evidence. Repair binary I/O and prove complete output equality and storage amplification before benchmarking again. |

The older notes already state some of these boundaries. Their problem is not
that they hide their assumptions; it is that the assigned-scenario arithmetic
does not yet carry a full journal contribution. A clean redesign would start
with one falsifiable question, an implemented mechanism, a real baseline and
a workload-specific success criterion.

### If the parked design notes are revived

- **Paper 1, recurrent-state streaming:** Replace the Transformer equation
  that treats each context/head lookup as a queue-depth-one random read. Compare
  contiguous or paged KV scans and weight offload against recurrent weights and
  state under explicit memory budgets, queue depths and measured byte/latency
  traces. Keep the fixed-state advantage, but tie it to the particular workload
  and storage layout that produces it.
- **Paper 2, compression and thermal:** First specify and encode the proposed
  record, including group layout, codebooks, sparse positions, exceptions,
  padding and headers. Test reconstruction quality and a real decode kernel.
  Derive byte demand from a request rate; then distinguish fixed offered work
  from saturated storage, and measure power and temperature before making a
  thermal claim.
- **Paper 3, scheduling and prefetch:** Implement one complete speculative
  decode or gate-prefetch policy. Capture acceptance from an actual model trace,
  charge proposal, verification, rollback, state-copy, wrong-read and late-read
  costs, and compare with deterministic next-layer read-ahead. Report paired
  completion and token-quality results rather than dividing assigned accepted
  tokens by an assumed sweep time.
- **Paper 4, resilient model arrays:** Narrow the scope to one durable update
  and recovery contract. Define failure detection, survivor reads, decode
  throughput, recovery destination and durable publication. Derive the update
  baseline from a write trace and compaction policy; validate recovery with
  fault injection or a calibrated simulator before combining it with the
  update mechanism.
- **BlockPack:** Rebuild every layout from the same logical table, preserve all
  multi-head outputs exactly, measure storage duplication, and fail on any
  short binary read. Only then compare aligned extents with contiguous and
  cached baselines using interleaved trials and verified device telemetry.

## Recommended venue choices

| Route | Fit for this work | APC position and current blocker |
| --- | --- | --- |
| **TMLR** | Best if the central contribution is the RWKV-7 precision result. The TMLR criteria prioritize technical correctness, and its FAQ says it has no preference against application papers. A focused version can keep the precision method/results and move the engine description and secondary systems results to an appendix or artifact. | CC BY 4.0 open access; the [official editorial policy](https://jmlr.org/tmlr/editorial-policies.html) explicitly imposes no fees on authors. Reformat and anonymize the manuscript, supplementary files, repository links and metadata. Strengthen independent evidence and decide whether to include a matched-byte RWKVQuant comparison. |
| **Software: Practice and Experience (SPE)** | Best fit if the paper remains a combined engine implementation and resource comparison. Its official scope explicitly welcomes system design/implementation and comparative analyses of software approaches. | Traditional subscription publication is the likely route without an open-access APC; confirm mandatory page/color charges and exact author fees before submission. The pack now exists; highest priority is evaluating it on another host under an enforced memory budget. |
| **Journal of Universal Computer Science** | A practical alternative if both open access and zero APC are required for the combined empirical paper. The [journal](https://lib.jucs.org/about#PublicationFeesandOperationCosts) accepts original computer-science research and explicitly charges no publication fees. | Adopt the journal style, explain the inference question to general CS readers, and disclose actual AI assistance. A release or community claim is not the scientific contribution. |
| **JMLR MLOSS** | Plausible only for a distinct short software article about a nontrivial ML inference toolbox. It is not a home for the long combined results paper. | Official instructions require a recognized open-source license and evidence of an active user community. The present custom engine license fails the license gate. As checked 24 November, the repository had no tags/releases, one star, two PRs and no public issues. [JMLR's author information](https://www.jmlr.org/author-info.html) explicitly confirms no publication fees. |
| **JOSS** | Plausible only as a distinct software paper. The revised article emphasizes reusable software workflows; a release and evidence of research use still matter. | No submission fees; diamond open access. The license is an immediate blocker. JOSS asks for six months of public development history with evidence of releases, public issues and pull requests. GitHub dates repository creation to 25 August 2026; if it was public from creation, 25 February 2027 is the earliest possible date for the six-month criterion. Confirm the actual public-launch date. There are no releases/issues and little community evidence yet. It also requires an AI-usage disclosure covering the project, which needs the author's full development-history knowledge. |
| **Journal of Systems Architecture** | Later option only if the paper establishes a genuine storage or memory architecture result. | Likely offers a subscription route without optional OA APC; confirm current fees. Device-level traffic/latency, a verified storage-active condition, an enforced memory budget and an integrated quality-qualified workload are all missing. |

The no-APC distinction matters: JOSS is explicitly free for both readers and
authors, while SPE's practical no-APC route would normally mean conventional
subscription publication rather than selecting paid gold open access. TMLR
and JMLR present as community open-access venues and list no author APC in the
checked author guidance, but venue policies should be rechecked before
submission. No submission or license decision has been made.

## Experiment roadmap

### 1. Completed: integrate the precision policy into a complete pack

On 24 November, two otherwise matched grouped-U8 g32 packs were built from the
2.9B checkpoint: all tensors quantized and the same representation with 196
BF16 normalization tensors. The non-normalization packed bytes were checked
identical. On the existing 384 targets, the NLL difference (preserve minus
uniform) is +0.000591 nat with a conditional source-stratified interval of
[-0.011750, 0.012932]. The mixed pack passes the unchanged short multi-step
qualification gate; uniform U8 fails. The extra payload is 802,816 bytes.
Three fresh requests give a 15.857-second median repeat time, but the earlier
production-pack comparison is an unpaired timing cohort. See the identity-
bound protocol and analysis in `evidence/2026-11-24-packed-norm/`.

This closes the integration gap but leaves no loss-reduction, speedup or
generalization claim. The runtime still requires the FP16 plan file. It also
does not establish physical SSD traffic.

### 2. Freeze a broader confirmatory quality study

Before candidate scoring, specify one primary normalization-policy contrast,
checkpoints, held-out sources, token windows, context horizons, tokenizer,
seeds, stopping rules, target counts and interval estimand. Use fresh source
files where possible and more than the three familiar sources. Include both
0.1B and 2.9B first, then add another compatible checkpoint if available.
Run multiple context horizons and longer scored continuations. Keep source
files as strata and report each checkpoint/source separately; window
resampling only estimates conditional variability inside the chosen set.
Record possible training-set overlap.

If claiming "equivalent quality," preregister a practically meaningful NLL
margin and analyze the confidence interval against that margin. A
non-significant contrast or interval containing zero is not an equivalence
test. If the manuscript remains limited to teacher-forced NLL, say so in the
title/abstract and avoid downstream-utility claims. If it makes an application
quality claim, add one held-out downstream or task-oriented evaluation.

### 3. Test the closest quantization baseline fairly

RWKVQuant is the closest related method, but a published score is not a
baseline. Reproduce or clearly scope a supported version for the same model.
Separate calibration and evaluation text. Match total encoded bytes across
the complete model, including embeddings, vocabulary head, scales,
codebooks, exceptions, headers and padding. Measure conversion/calibration
cost separately. If equal bytes cannot be achieved exactly, compare
quality-versus-total-byte curves and disclose adaptations. Keep Q4_K as a
runtime reference, not as a substitute for this method comparison.

The 0.1B bias-versus-scale result is interesting but exploratory and from six
windows on one checkpoint. Replicate it in the frozen study, keep complete
control-byte counts equal, then isolate overlapping location/bias effects
and layer-level contributions before claiming a minimal preservation rule.

### 4. Separate RAM, file cache and storage measurements

For SPE, first use a memory budget that is meaningful for the actual
deployment and report process working set, private commit, owned allocations
and file mappings separately. Interleave or randomize read-mode order and
hold the cache condition constant. The current pread timing cohort is
separate from mmap in time, its quality check contains one complete
64-target window, and its lower process working set does not imply lower
system RAM.

For JSA or any SSD-performance claim, go further: run a workload that exceeds
an explicitly stated RAM cap, record device model/firmware and temperature,
and capture physical device bytes, latency and queue depth using device
telemetry. Verify that the reads reached the SSD. Do not infer device traffic
from provider counters or warm mmap reads. Thermal claims additionally need
a measured/calibrated drive-power and temperature response under offered
load.

### 5. Evaluate shared serving under arrivals, not just a fixed batch

The 3.52x result is promising for four simultaneous 0.1B requests. Next report
first-token latency and per-session completion, not only batch completion.
Vary staggered arrival times, prompt lengths and output lengths; add a
sequential baseline under the same warm/cold cache condition and several
repetitions. Measure per-request queueing, throughput and tail latency. Keep
state/token correctness diagnostics separate from timing and do not infer
online scheduling or SSD-I/O savings from the fixed warm batch.

## Editorial changes made in this review

The primary abstract now states that the precision result is a dense native
intervention, that the existing packed deployment does not use the tested
preservation policy, and that the two paths do not establish an integrated
runtime benefit. It adds target/window denominators and identifies the
teacher-forced metric. The introduction makes the separation explicit. The
generated title-page date is updated to 24 November 2026. The journal plan
records current venue criteria, no-APC routes and public repository facts.

The source evidence is versioned and extensive. The next gains require an
independent quality study, a matched-byte quantization baseline, a second
host, and memory-constrained end-to-end measurements, not broader claims
from the current single-host traces.

## Post-review evidence update, 24 November

The manuscript and venue table now include the completed-pack follow-up.
SPE remains the strongest fit for the combined implementation and resource
story; its main gap has moved from basic integration to independent-host and
budgeted-workload evidence. TMLR remains a reasonable no-APC route for a
focused precision paper, provided the claim stays on teacher-forced loss and
the small quality-gate integration is clearly scoped. Neither paper has
held-out task measurements. The software-only JOSS/MLOSS routes remain
blocked by separate license, community and article-shape criteria.

## Experiment priorities identified before the calibrated follow-up

1. **Algorithmic contribution.** The newest [equal-budget study](evidence/2026-11-24-matched-budget/README.md) holds complete aligned weight-file bytes fixed and changes which tensors receive BF16. Use several prespecified non-normalization draws and a separately calibrated sensitivity policy next. Report where each sits on the quality-versus-byte curve. A single draw cannot establish an optimal allocation.
2. **Application contribution.** Choose one public task with straightforward likelihood scoring (for example, multiple-choice completion). Freeze the prompts, splits, score normalization, answer order and acceptable change from resident FP16 before evaluation. Report paired question-level accuracy, disagreements, and uncertainty. More token-loss windows cannot establish task noninferiority.
3. **Deployment contribution.** The [format inventory](evidence/2026-11-24-native-inventory/README.md) finds only 35,404 bytes of descriptors in the 5.90 GB 2.9B native planning file. Build a streaming-only descriptor reader, bind it to the pack and reject unsupported backends. Run the same pack with and without the full native reference present; compare every scored logit/state, count actual installation bytes, and repeat on a second CPU host with an enforced memory limit. A successful comparison would support a practical deployment claim without relying on physical-SSD extrapolation.

## Official sources checked

**Subsequent action.** The first two priorities above led to a [separate frozen study](evidence/2026-11-24-calibrated-allocation/README.md): rank every eligible vector using calibration gradients, enforce equal serialized budgets, then compare the deployed packs and the same four independent agreement paradigms. No task noninferiority margin was set. The [revised venue recommendation](JOURNAL_PLAN.md#recommendation-for-the-allocation-paper) centers this case study for J.UCS. For a further paper, prioritize a second budget and a harder benchmark before extending the timing study. The compact planning-file proposal is an independent systems question.

- [TMLR author guide](https://jmlr.org/tmlr/author-guide.html),
  [FAQ](https://jmlr.org/tmlr/faq.html), and
  [venue scope](https://jmlr.org/tmlr/).
- [JMLR MLOSS scope and instructions](https://jmlr.org/mloss/mloss-info.html).
- [JOSS submission policy](https://joss.readthedocs.io/en/latest/submitting.html),
  [review criteria](https://joss.readthedocs.io/en/latest/review_criteria.html)
  and [author fee statement](https://joss.theoj.org/about).
- [SPE aims and scope](https://www.wiley.com/en-us/Software%3A+Practice+and+Experience-p-1097024X).
- [GitHub repository metadata](https://api.github.com/repos/Kaboomlolxd/SSD-RWKV-engine),
  [release records](https://api.github.com/repos/Kaboomlolxd/SSD-RWKV-engine/releases),
  [tags](https://api.github.com/repos/Kaboomlolxd/SSD-RWKV-engine/tags)
  and [public issues/PRs](https://api.github.com/repos/Kaboomlolxd/SSD-RWKV-engine/issues?state=all).

## Completed calibrated comparison

| Checkpoint | Native NLL, calibrated minus normalization (conditional 95% interval) | Grammar correct, calibrated | Grammar correct, normalization |
| --- | ---: | ---: | ---: |
| 0.1B | -0.001869 [-0.005643, +0.000594] | 248/256 | 248/256 |
| 2.9B | +0.000828 [+0.000170, +0.001528] | 246/256 | 246/256 |

These are the measurements that replace the earlier proposal for a strong allocation comparator and an independent task. They support a scoped RWKV-7 study; noninferiority across tasks, generality across model families and end-to-end gains on a second host remain open.
