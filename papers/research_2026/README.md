# SSD-RWKV combined research paper

This directory preserves the technical report, draft articles and saved
experiment records. Journal submission is no longer planned. Live reruns
require preparing inputs again; see the [artifact note](REPRODUCE.md#after-the-local-storage-cleanup).

The primary manuscript by **Jincheng Shen** combines precision allocation and engine evaluation in one paper:

[PDF](main_technical_report.pdf) | [Editable Markdown](sources/main_technical_report.md) | [LaTeX](main_technical_report.tex)

For the journal version, see the [J.UCS engine article](jucs/README.md). It draws from the same studies as the full report and uses the precision evaluation to explain the quality cost of the deployment choices. The [calibrated allocation experiment](evidence/2026-11-24-calibrated-allocation/README.md) adds a global, data-dependent comparator, two reusable codec maps, an independent grammatical decision task, and checks against native execution. The [selection results](evidence/2026-11-24-calibrated-allocation/SELECTIONS.md) and [cross-file analysis](evidence/2026-11-24-calibrated-allocation/CROSSFIT.md) explain where the precision budget went.

The 24 November revision uses a conventional introduction, related work,
design, methods, results, discussion and conclusion. A follow-up after the
editorial review adds a complete-pack comparison: the normalization-preserving
g32 pack passes the fixed multi-step gate that uniform U8 fails, though it
does not lower NLL on the reused text windows. Equal-byte component
interventions and complete 2.9B inference supply additional results.
Appendices A-C contain additional precision analysis, supplemental systems
results and reproducibility details. The evidence ledger is a separate
reference document rather than an opening section of the paper.

The [matched-budget evaluation](evidence/2026-11-24-matched-budget/README.md) compares retaining normalization versus spending exactly the same aligned file bytes on other same-width recurrent vectors. The [0.1B checkpoint report](evidence/2026-11-24-matched-budget/small_results.md) finds a 0.01881-nat lower target loss for normalization at 256 context tokens, with a conditional 95% interval excluding zero. A separate [weight-space audit](evidence/2026-11-24-budget-weight-error/README.md) and [format inventory](evidence/2026-11-24-native-inventory/README.md) quantify what each choice actually stores.

The paper includes the four earlier research plots, three new plots of the
saved component, deployment and shared-session measurements, and the engine
diagram. The paired pilot-contrast plot has a corrected endpoint baseline.
References follow all appendices. See the [figure inventory](figures/README.md).

The earlier [focused precision draft](01_recurrent_control_precision.pdf)
is retained as a working note. Its numerical
results and essential methods are now included in the primary manuscript.

The current manuscript centers on [practical claims and their evidence](PRACTICAL_CLAIMS.md).
The combined paper compares an executed 2.9B grouped-U8 pack with native
FP16 and Q4_K, using matched prediction targets, complete request traces and
whole-process working set. It distinguishes active weight payload, required
installation files and process memory. The new pack study quantifies the
preservation cost and scopes its quality gate. The software draft explains
how developers can use the engine to make these deployment choices.

The [journal plan](JOURNAL_PLAN.md) prioritizes J.UCS for the engine systems article. The [earlier review](REVIEW_AND_BRAINSTORM.md) also considers TMLR for the precision variant and SPE for the combined implementation and evaluation.
The [short software paper](../software_2026/paper.md) remains a separate
draft. JOSS and JMLR MLOSS are not eligible under the current custom
SSD-RWKV Engine License 1.0; the revised short draft emphasizes software use, and JOSS still needs a longer public development record, a release, an accurate AI-use disclosure and stronger evidence of research use. JSA remains a
later target pending integrated physical-storage measurements.

Papers 1 through 4 and BlockPack remain design notes under `../`. Their scenario inputs and unresolved mechanisms are not empirical results in the combined paper. Their status is documented in the parent README. The earlier precision draft shares the same data and does not constitute independent evidence.

The supporting records include a claim ledger, window-level paired effects,
explicit weighting and multiplicity language, and a portable recorded-evidence
audit. These additions improve auditability; they do not expand the underlying
selected-checkpoint studies into a population-level validation.

The 30 October follow-up adds selected validation windows for 0.1B and 2.9B checkpoints and an unequal-prompt batching study. The 2.9B result is a short scale check; the batching counters are logical provider bytes under a warm page cache. Neither establishes physical-SSD traffic, downstream quality equivalence or an integrated compact-runtime advantage.

The 12 November revision adds an identity-checked reanalysis of that evidence
and a frozen normalization-component experiment on fresh, disjoint 0.1B
windows. The new experiment separates affine weights and biases, attention
and block normalization, and checks floating-point rounding. Its 512-target
windows follow 256 context tokens. It remains a teacher-forced numerical
study through dense native uploads. See [reproduction instructions](REPRODUCE.md).

The practical deployment record adds 384 scored targets per primary
configuration and nine fresh timing processes. A separate read-interface
extension retains one complete 64-target diagnostic window, its documented
protocol deviation, and three fresh request-timing processes. The new batch
diagnostic checks every internal session state and token at 112 positions.
Tokens and states match exactly; logits have small numerical differences.
See the claim ledger for measured values and configuration-specific scope.

## Archived release material

The submission bundles under `release/2026-10-22/` are an earlier snapshot. The [journal reading-copy page](jucs/README.md) identifies the current local review package and the matching standalone source. The review package has not been deposited or submitted. Author name and lack of affiliation are confirmed. ORCID and public contact details are omitted because none was supplied.

Both current manuscripts, their editable manuscript sources and author-created figures are licensed under **CC BY 4.0**, selected by the author on 22 October 2026. See [the manuscript license notice](LICENSE-manuscripts.txt) for scope. Author-created evidence records and derived analysis outputs use the scoped statement in [LICENSE-evidence.txt](LICENSE-evidence.txt). The current engine, research scripts and build tools use the [SSD-RWKV Engine License 1.0](../../LICENSE), with [NOTICE](../../NOTICE) and network attribution obligations. No MIT grant has been made. Third-party inputs retain their original rights. [Licensing options](LICENSING_OPTIONS.md) explains the distinction between manuscript reuse, code permissions and patents.

The [historical submission guide](SUBMISSION_GUIDE.md) records the former
release plan. The [reproduction guide](REPRODUCE.md) gives input hashes,
source access, commands and claim boundaries. The evidence archive under the
ignored `release/` directory contains scripts and recorded text/JSON with no
model weights or full corpora.

## Build and prepare

The PDFs use standard LaTeX fonts and pdfLaTeX. They do not require Georgia, Arial, XeLaTeX, shell escape or a local bibliography program.

```powershell
./build.ps1
```

The default build generates and compiles only the combined paper, with two
pdfLaTeX passes. `./build.ps1 -IncludeWorkingNote` also rebuilds the earlier
precision note when explicitly needed. An existing Python and a TeX
distribution with the standard packages in the preamble are required.

The figure PDFs are already present. To regenerate the later plots and the
corrected paired pilot contrasts with Matplotlib and NumPy installed, run
`python build_manuscript_figures.py` from this directory. The script reads
saved analyses and writes their plotted values and source hashes to
`evidence/2026-11-15-visuals/figure_provenance.json`.

`prepare_release.py` is pinned to `release/2026-10-22/`. Do not run it to
refresh this revision because it targets the historical snapshot. A future
release needs a new dated destination and a fresh package, hash, compilation
and rendering audit. The preparation script also needs the local ignored
`artifact_tools/` scripts, NumPy and ReportLab for offline reanalysis and the
vector figure. Downloaded evidence-ZIP users can run the contained analysis
without the original local archive. They need only NumPy. Native model reruns
have additional dependencies explained in REPRODUCE.md.

## Evidence checked in this revision

The 24 November editorial review clarified the separation between the precision
intervention and compact-pack deployment evidence. A subsequent follow-up ran
two matched full packs, scored both on the recorded windows, qualified the
normalization-preserving pack and measured its complete requests. The
15 November revision merged the earlier evidence into
one shorter manuscript. It made the precision result prominent in the
abstract and first results subsections and moved audit details to Appendix C.
The later November pass restored research plots, added figures for current
results, revised the prose and moved references after the appendices. The
[24 November editorial audit](evidence/2026-11-24-editorial-audit/manuscript_audit.json)
records the pre-follow-up 15-page build and saved-record reanalysis. The
[complete-pack follow-up records](evidence/2026-11-24-packed-norm/README.md)
include the frozen protocol, gate reports, per-target scores, request trials
and derived analysis. That 17-page build preceded the equal-budget follow-up. The
[15 November manuscript audit](evidence/2026-11-15-visuals/manuscript_audit.json)
records that version's hashes, compilation and rendering checks. The
[initial consolidation audit](evidence/2026-11-15/manuscript_audit.json) and
earlier audits remain dated snapshots.

The 12 November revision:

- Reanalyzed the October per-target records with identity and byte-accounting
  checks, source-stratified resampling and leave-one-source-out effects.
- Ran nine frozen normalization policies on six fresh, disjoint windows,
  with 3,072 scored targets per policy and exact dense round-trip parity.
- Recorded per-control reconstruction errors and native payload changes,
  checked source BF16 and native FP32 normalization identities, and tested
  FP16 rounding and BF16 source restoration.
- Reanalyzed the complete November record in a separate output directory.
- Ran the artifact-identified 2.9B FP16, g32 mmap and Q4_K comparison, with
  complete request and process-memory records in three rotating orders.
- Documented the slow pread quality extension's stop after one complete
  window, then froze and ran a separate three-process timing protocol.
- Checked every internal batch session at 112 positions, recording token IDs,
  state and logit hashes, exactness flags and numerical errors.
- Revised both manuscripts, drafted the short software paper, and documented
  journal eligibility and remaining evaluation requirements.

The earlier revision:

- Ran the frozen 30 October follow-up for selected-window precision on the 0.1B and 2.9B checkpoints and unequal-prompt shared-session timing on the local CPU engine.
- Recorded per-target losses, source and script hashes, provider byte counters and paired intervals under `evidence/2026-10-30/`.
- Recomputed text means and intervals from per-target recorded measurements, with explicit window pairing and token hashes.
- Recomputed the paired precision contrasts and reproduced the recorded continuation-check counts.
- Audited the estimand, equal-window weighting, relative effect sizes and exact sign sensitivity from the released evidence.
- Generated the figure from the recomputed JSON rather than hand-entered values.
- Compiled the two current manuscripts and five connected technical notes with pdfLaTeX.
- Rendered and reviewed every page of the seven current PDFs.

The follow-up used the existing local engine, checkpoints and dataset files. It is not a clean-machine reproduction, a full-corpus evaluation, a downstream task study or a run against physical SSD counters. The earlier 22 October release bundles remain unchanged and should not be submitted as the current revision. Unrelated working-tree changes were preserved.

## Completed calibrated comparison

| Checkpoint | Native NLL, calibrated minus normalization (conditional 95% interval) | Grammar correct, calibrated | Grammar correct, normalization |
| --- | ---: | ---: | ---: |
| 0.1B | -0.001869 [-0.005643, +0.000594] | 248/256 | 248/256 |
| 2.9B | +0.000828 [+0.000170, +0.001528] | 246/256 | 246/256 |

[Full comparison and independent task/probe checks](evidence/2026-11-24-calibrated-allocation/RESULTS.md).
