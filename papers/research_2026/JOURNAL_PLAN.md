# Journal plan and evidence requirements

> Historical planning note. Journal submission is no longer planned.

Revision: 25 November 2026. This is an editorial and experimental plan, not a
claim of eligibility, submission or acceptance. The engine is the research
artifact. The papers must explain what its experiments teach a reader.

## Recommendation for the combined engine paper

**Primary no-fee target: J.UCS as an original research article.** The [reading copy](jucs/engine_systems.pdf) uses the publisher's style and leads with controlled shared execution, local worker serving and pack deployment, with precision allocation in a supporting role. The [author instructions and fee policy](https://lib.jucs.org/about#PublicationFeesandOperationCosts) cover original research across computer science and state that authors pay neither submission nor publication fees. Confirm the author disclosure and contact details and provide the exact public artifact before submission. Keep the precision draft as a working variant.

The adoption question is distinct from the research question. A reader can
apply the layer-sharing idea to another runtime that can keep weights active
while updating independent session states. A reader can also reuse the method
for accounting for deployment bytes and validating the plan against the
checkpoint. The existing evidence supports these concrete mechanisms on
RWKV-7. It leaves open whether the resource tradeoffs carry to other hardware,
runtimes and workloads. The highest-value addition before submission is an
outside replication of one headline result, using the
[reader recipe](jucs/REVIEWER_START.md). That evidence does not require an
established community. An unknown repository is a larger issue for a
software-description submission than an original research article.

The reviewer-facing question is practical: what do layer sharing, worker replication and a metadata-only native plan change in real recurrent CPU inference, and what quality costs arise from the packed weights being served? The 2.9B metadata-plan result shows one concrete reduction in required model-artifact storage. The central contribution is the tested implementation and its measured tradeoffs, not a general scheduling or quantization algorithm. The [two scored masks](evidence/2026-11-24-calibrated-allocation/SELECTIONS.md) were chosen using calibration data. Both retain all attention-normalization biases and scales, while spending roughly a third of their slots elsewhere. The [cross-file check](evidence/2026-11-24-calibrated-allocation/CROSSFIT.md) shows this pattern reflects transferable local sensitivity across those excerpts. Quantifying what changes in native execution and in actual grammatical decisions is the contribution; floating-point normalization and sensitivity-guided quantization are established practices.

The precision section remains a secondary empirical contribution with limited architecture and task coverage. There is a specific subject precedent: Buron, Erbslöh and Schiele, [“Reducing Memory and Computational Cost for Deep Neural Network Training with Quantized Parameter Updates”](https://doi.org/10.3897/jucs.164737), *J.UCS* 31(9), 963–979 (2025). It isolates how weights are updated during training, whereas this paper studies which pretrained vectors to preserve during inference. It shows that the journal publishes focused empirical work about where precision is spent. Its different workload and method supply neither a numerical baseline nor an acceptance prediction for this paper.

The case for review is stronger than a comparison with one random policy. It remains limited to two checkpoints in one family, one principal budget per model, a near-ceiling English agreement task and one CPU path. The evidence does not justify a new universal allocation algorithm. A different architecture or a second fixed byte budget with a harder prespecified task would bear directly on generality. More latency trials would not resolve that scientific question. JOSS and MLOSS would evaluate the software and its research community; a license change alone would not improve the evidentiary case for this research article.

The strongest practical objection is that the ordinary 2.9B native-safe g32 policy already keeps small controls dense for only 1.50 MiB more than the normalization pack (about 0.043% of the weight file). State this comparison in the main text. The paper can answer a fixed-allocation question and quantify sensitivity; it cannot claim that most deployments need a calibration pass to save that amount. A comparison at substantially tighter matrix and vector budgets would matter more than further runs at this same point.

## Other venues and one primary submission

The submission candidate is `jucs/engine_article.md`; the extended source is `sources/main_technical_report.md`. Their results lead with shared execution, HTTP worker scaling and pack-bound native plans. The allocation study follows those systems results. The older precision draft and the focused J.UCS allocation article are working variants. Submit one primary research paper at a time. J.UCS is the practical first choice given the stated no-fee preference. SPE is a systems-focused alternative if its subscription-route charges and current author rules are confirmed directly.

| Venue | Article shape | Present fit and APC route | Readiness gaps |
| --- | --- | --- | --- |
| TMLR | Focused empirical paper on recurrent-control precision | Best fit if the intended contribution is the RWKV-7 precision result. TMLR emphasizes technical correctness, welcomes application work without a method preference, and permits appendices. It is open access under CC BY 4.0; its [editorial policy](https://jmlr.org/tmlr/editorial-policies.html) explicitly imposes no fees on authors. Use its official format and anonymize the submission and supplements. | The 2.9B pack passes a small qualification probe; its 384-target comparison reused known text. The newer equal-budget protocol adds two related checkpoints, four text files and paired context horizons. It compares with one fixed non-normalization allocation. The subsequent calibrated follow-up adds a data-dependent competitor and an independent grammatical task. Stronger generality claims need more budgets, a broader task sample and preferably an architecture outside RWKV-7. |
| Software: Practice and Experience (SPE) | Combined implementation and resource-evaluation paper | Strongest journal fit for the engine-and-tradeoffs framing: the official scope explicitly includes practical software techniques, system design and implementation, and comparative analyses. Its conventional subscription route is the likely no-OA-APC option; verify mandatory page or other charges before submission. | The complete-pack preservation experiment and quality-qualified request timing are now recorded. Add an independent host, a memory-constrained end-to-end workload, and a paired timing cohort against the production pack. Keep the caveats about warm-cache reads, known windows, limited target counts, one-host worker scaling and the single-pack metadata-plan validation prominent. |
| Journal of Universal Computer Science (J.UCS) | Original empirical computer-science article | A fee-confirmed alternative for the combined systems paper. Its [official scope and author instructions](https://lib.jucs.org/about#PublicationFeesandOperationCosts) cover all computer-science areas and explicitly say no publication fees are charged to authors. Broader readership than SPE; write for readers unfamiliar with RWKV. | Center the paper on measured engine behavior that a reader can reproduce. Explain why the tests use RWKV-7, limit claims to the checkpoints and hardware observed, use the J.UCS style, and complete the author AI disclosure. A broad scope is not a substitute for a novel, well-supported contribution. |
| JMLR MLOSS | Separate, short software-description article | The software is in scope as an inference toolbox, but the present repository is not eligible: its custom license is not a recognized OSI-approved license. MLOSS calls for a four-page description, an open license and evidence of an active user community. [JMLR's author information](https://www.jmlr.org/author-info.html) explicitly states that there are no publication fees. | License decision by the author; public release and clean installation; documented testing across supported environments; and evidence of users/contributors. As checked on 24 November, the repository was created 25 August, has no tagged release, one star, two PRs and no public issues. That snapshot does not document an active user community. The current long research paper is not the MLOSS article. |
| JOSS | Separate, short software-description article | JOSS explicitly has no submission fees and is diamond open access. The current license is an eligibility blocker; the short draft now emphasizes research workflows in keeping with JOSS's guidance. | The author must decide whether to adopt an OSI-approved license. JOSS also asks for at least six months of public history, releases, public issues or PRs, research impact and an AI-usage disclosure. GitHub dates repository creation to 25 August 2026; if it was public from creation, 25 February 2027 is the earliest possible date for the six-month criterion. Confirm the actual public-launch date. There are no releases or issues and only two PRs. Document a clean install/example, release the artifact, establish broader research use and complete the AI-use disclosure. |
| Journal of Systems Architecture (JSA) | Later storage/memory architecture study | Potential future home for a storage and memory architecture result. A traditional subscription route may avoid an optional open-access APC; check current fee terms directly before choosing it. | The measured design needs a wider storage and memory pressure evaluation to make this the primary target. A Windows private commit cap is distinct from an enforced total-memory budget; device-wide read counters do not identify per-operation latency or isolate SSD controller behavior. |

The combined paper centers on the implemented weight-provider and backend
contract, shared execution, request-serving tradeoffs, deployment artifacts
and a scoped precision-allocation comparison. Supporting state
and retention results are summarized in its appendix. Historical scenario
proposals remain in separate notes and are excluded from its measured results.

## Follow-up experiment, 24 November

The post-review pack experiment evaluates all-U8 g32 against an otherwise
matched pack retaining BF16 normalization values. The mixed pack passes the
existing three-prompt, eight-step quality gate, while uniform U8 fails. On the
same 384 selected text targets, preserving normalization changes mean NLL by
+0.000591 nat; the source-stratified conditional interval is
[-0.011750, 0.012932], so this does not establish a loss reduction or
equivalence. The 802,816-byte increment is 0.022% of the complete payload.
The pack's repeated 16-token request has a three-process median of 15.857
seconds. This resolves the previous lack of an integrated pack result, but
does not establish task quality, a speedup, generalization, or reduced
installation size. SPE remains the strongest home for the combined systems
story; TMLR remains viable for a narrower precision paper after stronger
independent validation. JOSS and MLOSS eligibility gates are unchanged.

## What the equal-budget protocol adds

The [next study](evidence/2026-11-24-matched-budget/README.md) holds the entire aligned weight file fixed and pairs continuations across two context lengths in two checkpoints. The [0.1B result](evidence/2026-11-24-matched-budget/small_results.md) shows a lower loss at identical weight-file bytes on the four specified text files. The [weight-space calculation](evidence/2026-11-24-budget-weight-error/README.md) shows that preserving the control vectors actually removes more raw squared error at both sizes. This makes the measured output comparison more informative. It is still a comparison against one allocation. Add several independently drawn controls and a separately calibrated baseline before making a general policy recommendation. For a systems submission, the [planning-file inventory](evidence/2026-11-24-native-inventory/README.md) identifies a concrete engineering target for removing the 5.90 GB reference-file dependency.

## Precision comparison requirements

The focused question is whether normalization requires a distinct precision
policy when RWKV-7 controls use grouped U8. The claim concerns the codec,
native conversion path, checkpoint and token windows that were tested.
Sensitivity-aware quantization and mixed precision already have extensive
prior work.

RWKVQuant is the closest baseline. Its headline result is for RWKV-6-14B at about three bits, whereas these full g32 experiments use RWKV-7 and a different byte budget. Its published speedup and accuracy are not comparable measurements. It selects scalar and vector
representations through proxies for weight distributions and optimizes
codebooks for element-wise multiplication. Reproducing it requires more than
copying a published score into a table. Fix a supported common checkpoint,
publish any adaptation required for RWKV-7, hold calibration and evaluation
text separate, and compare at the same complete encoded bytes. Count
embeddings, vocabulary head, controls, codebooks, exceptions, headers and
alignment. If exact byte matching is impossible, report a quality versus byte
curve. Report calibration and conversion costs separately from inference.

The 12 November component study is exploratory. Its protocol was fixed after
the October results were known. It separates affine scale from bias and
attention normalization from block normalization, and checks FP16 and BF16
rounding. Its six windows avoid the prior 0.1B windows and use 256 context
tokens followed by 512 targets. This tests longer teacher-forced trajectories
on the same checkpoint. It cannot establish a universal causal mechanism or
substitute for a downstream evaluation.

Its result strengthens the question. At equal control bytes, bias
preservation leaves a 0.012701-nat residual, versus 0.137577 for scale
preservation. Preserving attention normalization leaves 0.011736. The source
normalization values are BF16, and FP16 rounding has a 0.0000305-nat effect.
The claim should therefore concern the tested affine-U8 encoding and value
distribution. It should not claim a universal FP32 requirement. A next
component test should separate the bias/location intersection and check
individual layers on another checkpoint before proposing a minimal policy.

Next, freeze a confirmatory precision policy before inspecting new results.
Use additional checkpoints where available, multiple source files rather
than only more windows from a file, and several context horizons. Choose any
acceptable-loss margin before scoring if equivalence is the question. A
bootstrap interval spanning zero does not establish equivalence. Document
training-overlap uncertainty. Treat windows as conditional units within
files, not independent samples of a model population.

The existing PDF names its author and identifies the software repository.
TMLR requires an anonymized submission and supplementary material. Create a
separate submission copy, remove identifying repository links and metadata
from it, and use the current official template. Do not overwrite the named
preprint. Under the current ethics guidance, include a statement of broader
impact if the work carries a significant risk of harm; make and document that
assessment. The manuscript's CC BY 4.0 selection matches TMLR's stated
submission license. Software licensing remains separate.

## Software paper and JOSS / MLOSS eligibility

The short draft describes the research need, software architecture, related
tools and present research use. It does not duplicate the long numerical
study or promise SSD performance. Installation commands belong in the
documentation, and the paper links to them.

JOSS requires an OSI-approved license; MLOSS asks for a recognized open-source license and points authors to the OSI list.
The repository uses the custom SSD-RWKV Engine License 1.0, which the project
itself identifies as non-OSI-approved. The manuscript's CC BY 4.0 license
does not change the code license. Changing a software license is an author
decision, not an editorial fix. See ../../docs/LICENSING.md; third-party
components retain their own terms.

The JOSS guidance requires at least six months of public development history,
and evidence of releases, public issues and pull requests. GitHub dates repository
creation to 25 August 2026. If it was public from creation, 25 February 2027
is the earliest possible date for that criterion; a later public launch moves
that date later. Confirm the actual public-launch date before relying on this
calculation. As checked on 24 November, the
repository has no tagged release, two public pull requests, no public issues
and one star. This is not evidence of an active user community for MLOSS or
the broader research use sought by JOSS. Current public evidence comes from
the project's own experiments; external adoption has not been established.
JOSS also requires an AI usage disclosure. The author will need to record the
tools and models used across the code, paper and documentation, and confirm
human review; the complete history should not be guessed in this plan.

JOSS further says that its short paper should not focus on new research
results. The revised software draft describes how to run a matched-byte
comparison and separate provider reads from process memory. Independent
research uptake still needs evidence. Either unmodified GPLv3 or AGPLv3
could address the license criterion if the author controls the necessary
rights. See the [copyleft decision note](../../docs/COPYLEFT_OPTIONS.md).
JMLR MLOSS has a different review format (up to four pages) and
also requires an open-source license and an active software community. The
current standalone software article is not a submission-ready MLOSS or JOSS
paper.

Before a later software submission, provide a tagged source release and
archive identifier, verify installation in a new environment, run the small
synthetic example, and document how a researcher supplies model assets. Add
the relevant support and contribution information if it is absent. These
steps improve the artifact regardless of venue.

## Systems evaluation for SPE and JSA

Use one fixed source revision, model, tokenizer and quality-qualified pack.
Record source changes, compiler and native-library hashes. The comparison
should include resident native inference, the bounded provider path, and
shared scheduling through the same API. Change one policy at a time.

| Axis | Required measurement | Interpretation rule |
| --- | --- | --- |
| Quality | Per-target loss and a held-out task set for the exact deployed pack | Numerical experiments using dense uploads do not qualify a packed runtime. |
| Memory | Peak process RSS/private bytes plus owned provider, backend, scratch and state allocations | Do not add mapped address space to RSS or call a provider cap total RAM. |
| Completion | End-to-end prefill, first-token latency, decode, total completion and variation over repeated paired runs | Report the timing boundary and setup costs. A ratio of medians is not the median paired ratio. |
| Concurrency | Simultaneous and staggered arrivals, unequal prompt and output lengths, exact token and state checks where claimed | A short batch's total completion does not establish fairness or service throughput. |
| Storage | Logical requested bytes, physical device bytes, latency and queue depth, reported separately | Warm file-backed reads can be served by RAM. Process I/O counters alone may not identify physical storage traffic. |
| Reuse | Packed execution versus decode-once execution, including one-time cost and resident bytes | Report eviction and actual reuse before claiming an amortized benefit. |
| Portability | Another CPU host and a documented fresh environment | One-host timings are implementation observations, not hardware scaling laws. |

For JSA, use a workload that genuinely exceeds the allowed memory budget and
verify the source of reads with device telemetry. Declare how a cold condition
is established and verified. Report SSD model, firmware, filesystem,
temperature, power policy, free capacity, request size, alignment and queue
depth. Repeat controlled warm and storage-active conditions, and retain the
request trace. This evaluation is still pending. The current study does not
justify a storage bandwidth or thermal claim.

## Editorial consolidation, 15 November

- Combined the precision and engine studies into one active research paper.
- Made normalization preservation and equal-byte component tests prominent
  in the abstract and results.
- Integrated evidence into methods and results, with provenance and
  supplemental studies in appendices.
- Shortened the manuscript and made the combined paper the default build.

## Editorial and venue review, 24 November

- Revised the abstract to separate the dense control-precision intervention
  from the existing packed-model deployment benchmark. Neither result is
  described as proof of an integrated mixed-precision runtime benefit.
- Updated the title-page date and added official venue criteria, fee-route
  caveats, current public repository facts and eligibility gates.
- Prioritized TMLR for a focused precision paper and SPE for the combined
  engine evaluation; JOSS, MLOSS and JSA remain conditional routes.
- The inference follow-up was run after the editorial review; see the
  separate experiment record below.

## Evidence and drafting work, 12 November

- Rewrote the two current abstracts around concrete questions and results.
- Added a common loss estimand, a local normalization perturbation identity,
  memory ownership accounting and an explicit decode-retention condition.
- Expanded the closest-work comparison without using unmatched published
  scores as baselines.
- Added an identity-checked reanalysis of the October evidence, with
  source-stratified resampling and leave-one-source-out sensitivity.
- Added the frozen 12 November component experiment and its recorded outputs.
- Corrected decimal GB labeling and the description of complete-run provider
  bytes in the systems paper.
- Drafted a separate short software paper. The engine license is unchanged.

## Sources checked

Official policies can change. Recheck them immediately before submission.
Retrieved excerpts and response hashes are in
`evidence/2026-11-12/source_review.json`.

- [TMLR author guide](https://jmlr.org/tmlr/author-guide.html) and
  [FAQ](https://jmlr.org/tmlr/faq.html).
- [JMLR MLOSS scope](https://jmlr.org/mloss/) and
  [submission instructions](https://jmlr.org/mloss/mloss-info.html).
- [JOSS submission guidance](https://joss.readthedocs.io/en/latest/submitting.html),
  [review criteria](https://joss.readthedocs.io/en/latest/review_criteria.html)
  and [about page](https://joss.theoj.org/about).
- [SPE aims and scope](https://www.wiley.com/en-us/Software%3A+Practice+and+Experience-p-1097024X).
- [Public repository metadata](https://api.github.com/repos/Kaboomlolxd/SSD-RWKV-engine),
  [releases](https://api.github.com/repos/Kaboomlolxd/SSD-RWKV-engine/releases)
  and [issues and pull requests](https://api.github.com/repos/Kaboomlolxd/SSD-RWKV-engine/issues?state=all).
- JOSS [submission guidance](https://github.com/openjournals/joss/blob/main/docs/submitting.md)
  and [review criteria](https://github.com/openjournals/joss/blob/main/docs/review_criteria.md)
  on its official source repository.
- [RWKVQuant](https://arxiv.org/abs/2505.03803).
- [Quamba](https://arxiv.org/abs/2410.13229).
- [Quamba2](https://arxiv.org/abs/2503.22879).
- [MambaQuant](https://arxiv.org/abs/2501.13484).

## Completed calibrated comparison

| Checkpoint | Native NLL, calibrated minus normalization (conditional 95% interval) | Grammar correct, calibrated | Grammar correct, normalization |
| --- | ---: | ---: | ---: |
| 0.1B | -0.001869 [-0.005643, +0.000594] | 248/256 | 248/256 |
| 2.9B | +0.000828 [+0.000170, +0.001528] | 246/256 | 246/256 |

Both choices have the same number of BF16 slots, tensor record bytes and aligned weight-file bytes. Only observed-token NLL at context 256 is the native primary contrast. The grammar task uses a common decoded-weight evaluator with a separately reported native spot check. See the [audited results](evidence/2026-11-24-calibrated-allocation/RESULTS.md).

## Engine follow-up, 25 November

A paired shared-layer scale sweep was added for the standard RWKV-7 0.1B
checkpoint at 1, 2, 4 and 8 simultaneous requests. On a warm Windows CPU path,
four-token completion throughput reached 2.54 aggregate tokens/s at eight
sessions versus 1.12 sequentially; output tokens matched exactly. Logical
provider bytes fell by 72.5% at eight sessions. The same protocol on the
two-layer 0.01B benchmark checkpoint reproduced the byte-count reductions and
exact outputs, though its batch-two timing was noisy. This gives the engine
paper a second checkpoint and a measured batch-size curve, not an independent
host, a physical-SSD result, or an online serving result. Complete protocols,
raw records and audits are in
[the 0.1B study](evidence/2026-11-25-shared-scaling/RESULTS.md) and
[the 0.01B replication](evidence/2026-11-25-shared-scaling-001b/RESULTS.md).

The next high-value systems experiment remains a longer-output, fixed-budget
comparison with interleaved conditions on an independent host, including
end-to-end process memory and held-out quality. A genuinely storage-centered
paper still needs verified device reads and a deployment that does not depend
on the full FP16 planning checkpoint.

### Local HTTP service study

The 25 November HTTP study adds a service-facing property to the combined
systems article. For the 0.1B BF16 pack, four spawned workers improved
aggregate CPU throughput 1.73x at four concurrent requests and 1.49x at eight
relative to one worker, with exact output parity and zero failures. The cost
was 4.03 GB total worker RSS versus 1.03 GB for one worker. Four workers
reduced the service-wide p95 queue wait, while p50 time-to-first-token rose.
This is a fixed-wave local CPU result, not an online-service SLO. The run also
found and fixed incorrect zero-token usage reporting on the worker-backed HTTP
path. A measured RSS shortfall prompted a conservative ChatRWKV CPU worker
estimate; the revised 1.089 GB estimate is calibrated to one local profile.
The audited record is in
[the HTTP study](evidence/2026-11-25-http-workers/RESULTS.md).

For a publication claim beyond a single-host case study, repeat the load
curve on a second host, include longer completions and an arrival process, and
report total system memory. Keep the queue, TTFT, per-request latency, and
aggregate throughput tradeoffs separate. Do not use the successful fixed-wave
results to claim fairness, service-level objectives, or internet readiness.
